"""Train the INN f (and, from Phase 2, the warp estimator g).

    python scripts/train.py --config configs/default.yaml data.train=data/splits/train.tsv
"""
import argparse
import itertools
import math
import os
import random
import sys
from collections import deque
from pathlib import Path

import torch
import wandb
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wm import build_embedder, load_config
from wm.attacks import AttackSampler, ste
from wm.attacks import signal as S
from wm.attacks.signal import fix_length
from wm.backbones import FrozenDAC
from wm.data import AudioClips
from wm.keys import bits_to_signs, random_bits, signs_to_bits
from wm.losses import Balancer, MultiScaleMelLoss, TFLoudnessRatio, bit_loss
from wm.pipeline import embed_residual_inn, extract_scores_inn, set_snr
from wm.template import add_template
from wm.warp_estimator import WarpEstimator, unwarp, warp_loss


class Schedule:
    """Phase 1 (recovery) -> attack gate -> Phase 2 (ramp quality gradient, attacks, desync ranges)."""

    def __init__(self, cfg):
        self.s, self.w, self.b, self.st = cfg.schedule, cfg.weights, cfg.balance, cfg.strength
        self.phase = 1
        self.ramp_step = 0
        self.gate_window = deque(maxlen=self.s.gate_window)
        self.safety_window = deque(maxlen=100)
        self.paused = False

    @property
    def progress(self):
        return min(1.0, self.ramp_step / self.s.ramp_steps) if self.phase == 2 else 0.0

    def lambdas(self):
        """Loss weights, balancer shares (share_<loss>, ramped over Phase 2) and the SNR target."""
        p = self.progress
        start, target = self.b.shares_start, self.b.shares_target
        shares = {k: start[k] + p * (target[k] - start[k]) for k in start}
        if self.phase == 1:
            shares["warp"] = 0.0                                   # no g yet
        return {
            "bit": self.w.bit,
            "leftover": self.w.leftover,
            "warp": self.w.warp,                                   # g's own update
            "snr": self.st.snr_start + p * (self.st.snr_target - self.st.snr_start),   # used if fixed_snr
            **{f"share_{k}": v for k, v in shares.items()},
        }

    @property
    def attack_prob(self):
        return self.progress * self.s.attack_prob

    def update(self, clean_acc):
        """Call once per step; clean_acc is None when the batch was attacked."""
        if clean_acc is not None:
            self.gate_window.append(clean_acc)
            self.safety_window.append(clean_acc)
        if self.phase == 1:
            full = len(self.gate_window) == self.gate_window.maxlen
            if full and sum(self.gate_window) / len(self.gate_window) >= self.s.gate_acc:
                self.phase = 2
                print("attack gate open -> Phase 2")
        else:
            recent = sum(self.safety_window) / max(1, len(self.safety_window))
            self.paused = recent < self.s.safety_acc
            if not self.paused:
                self.ramp_step += 1

    def state_dict(self):
        return {"phase": self.phase, "ramp_step": self.ramp_step}

    def load_state_dict(self, d):
        self.phase, self.ramp_step = d["phase"], d["ramp_step"]


def infinite(loader):
    while True:
        yield from loader


def bit_acc(s, bits):
    return (signs_to_bits(s) == bits).float().mean().item()


def snr_db(x, x_wm):
    noise = (x_wm - x).pow(2).mean(-1)
    return (10 * torch.log10(x.pow(2).mean(-1) / noise.clamp(min=1e-12))).mean().item()


class Trainer:
    def __init__(self, cfg):
        self.cfg, self.dev = cfg, cfg.device
        self.dac = FrozenDAC(cfg.backbones.dac).to(self.dev)
        self.margin = cfg.loss.margin
        print(f"DAC latent dim C = {self.dac.latent_dim} | margin {self.margin}")

        self.f = build_embedder(cfg, self.dac.latent_dim).to(self.dev)
        self.g = None                                   # created when Phase 2 starts
        self.handover = False                           # True once g is accurate enough
        print(f"f params: {sum(p.numel() for p in self.f.parameters()) / 1e6:.2f}M")

        self.opt = torch.optim.AdamW(self.f.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        q = cfg.quality
        self.msspec = MultiScaleMelLoss(cfg.audio.sample_rate, q.n_mels).to(self.dev)
        self.loudness = TFLoudnessRatio(cfg.audio.sample_rate, **q.loudness).to(self.dev)
        self.balancer = Balancer(cfg.balance.ema_decay, cfg.balance.floor)
        self.attacker = AttackSampler(cfg.attacks)
        self.sched = Schedule(cfg)
        self.step = 0

        def loader(source):
            ds = AudioClips(source, cfg.audio.segment, cfg.audio.sample_rate, cfg.data.domain_weights)
            return infinite(DataLoader(ds, batch_size=cfg.train.batch_size, num_workers=cfg.data.num_workers,
                                       drop_last=True, pin_memory=True))
        self.train_data, self.val_data = loader(cfg.data.train), loader(cfg.data.val)
        if cfg.data.get("fixed_batch", False):      # debugging: the same clips every step (bits still random)
            self.train_data = itertools.repeat(next(self.train_data))
            print("data.fixed_batch: training on one fixed batch of clips")

    # ------------------------------------------------------------ helpers

    def start_warp_estimator(self):
        self.g = WarpEstimator(self.cfg.audio.sample_rate).to(self.dev)
        self.opt.add_param_group({"params": self.g.parameters()})
        print(f"g params: {sum(p.numel() for p in self.g.parameters()) / 1e6:.2f}M")

    def watermark(self, x):
        """Random bits -> (x_wm, y0, bits, signs, m_out). y0 = x + r is the watermarked audio before
        the template (where the quality losses apply); m_out is the INN's leftover message."""
        bits = random_bits(x.shape[0], self.cfg.payload.K, self.dev)
        signs = bits_to_signs(bits)
        r, m_out = embed_residual_inn(self.dac, self.f, x, signs)
        if self.cfg.strength.fixed_snr:                       # level set by the schedule, shape by f
            r = set_snr(r, x, self.sched.lambdas()["snr"])
        y0 = x + r
        x_wm = add_template(y0, self.cfg.template, self.cfg.audio.sample_rate)
        return x_wm, y0, bits, signs, m_out

    def simulated_undo(self, tau, pitch, B):
        """True warp with a random +-sim_error on every clip (used before the handover)."""
        e = self.cfg.warp.sim_error
        err_t = 1 + (torch.rand(B, device=self.dev) * 2 - 1) * e
        err_p = 1 + (torch.rand(B, device=self.dev) * 2 - 1) * e
        return tau * err_t, pitch + 12 * torch.log2(err_p)

    def shift_augment(self, y):
        """Random time shift of the decoder input (any sample offset, per clip), so decoding cannot rely
        on the window being aligned to the embedding segment. Modes (config train.shift_aug):
        pad (zeros in, the other end dropped), roll (circular), resample (slightly longer, random 1 s crop)."""
        a = self.cfg.train.shift_aug
        if not a.enabled:
            return y
        T, out = y.shape[-1], []
        for clip in y.split(1):
            if random.random() < a.prob:
                mode = random.choice(list(a.modes))
                k = random.randint(1, int(a.max_shift_s * self.cfg.audio.sample_rate)) * random.choice([-1, 1])
                if mode == "pad":
                    clip = S.time_shift(clip, k)
                elif mode == "roll":
                    clip = torch.roll(clip, k, dims=-1)
                else:                                                      # resample
                    r = random.uniform(1.0, 1.0 + a.resample_max)
                    clip = fix_length(S.resample_ratio(clip, r), T, random_offset=True)
            out.append(clip)
        return torch.cat(out)

    # ------------------------------------------------------------ one step

    def train_step(self, x):
        cfg, B, T = self.cfg, x.shape[0], x.shape[-1]
        lam = self.sched.lambdas()

        x_wm, y0, bits, signs, m_out = self.watermark(x)

        # Attack (only once the gate is open).
        if self.sched.phase == 2:
            y_att, name, tau, pitch, raw = self.attacker(x_wm, self.sched.attack_prob, self.sched.progress)
        else:
            y_att, name, tau, pitch, raw = x_wm, "none", 1.0, 0.0, None

        # Undo any warp, exactly as the decoder would.
        loss_warp = torch.zeros((), device=self.dev)
        y = y_att
        if self.sched.phase == 2:
            tau_t = torch.full((B,), tau, device=self.dev)
            pitch_t = torch.full((B,), pitch, device=self.dev)
            self.g.train()
            g_out = self.g(y_att)
            loss_warp = warp_loss(self.g, g_out, tau_t, pitch_t)
            if self.handover:
                tau_est, pitch_est = g_out[0].detach().exp(), g_out[1].detach()
            else:
                tau_est, pitch_est = self.simulated_undo(tau_t, pitch_t, B)
            # The undo reverses the attack on the un-cropped attacked audio (raw) when there is one;
            # g only sees the 1 s crop y_att. Attacks without gradient (pitch, stretch): straight-through.
            y = unwarp(raw if raw is not None else y_att, tau_est, pitch_est, T,
                       cfg.warp.undo_snap, cfg.warp.pitch_snap)
            if not y.requires_grad:
                y = ste(x_wm, y)

        y = self.shift_augment(y)                     # decoder window not aligned to the embedding segment

        # Decode: invert the INN (+ leftover loss on m_out).
        s = extract_scores_inn(self.dac, self.f, y)
        wm_losses = {"bit": bit_loss(s, signs, self.margin), "leftover": m_out.pow(2).mean()}
        q_losses = {"msspec": self.msspec(y0, x), "loudness": self.loudness(y0, x)}

        # f (embedding side): every loss is balanced at y0 (each gets its share, whatever its raw scale).
        # g: its own warp-loss gradient (g has only this loss; the balancer only reaches f).
        # The INN is also the decoder. Its decoding direction (the inverse) and m_out do not pass
        # through y0, so they get their own direct gradient: decode a detached copy of the audio
        # (so the embedding side is not counted twice) + the leftover term.
        wm = sum(lam[k] * wm_losses[k] for k in wm_losses)
        balanced = {"wm": wm, "warp": loss_warp, **q_losses}
        shares = {k[len("share_"):]: v for k, v in lam.items() if k.startswith("share_")}
        self.opt.zero_grad(set_to_none=True)
        if self.g is not None and loss_warp.requires_grad:
            torch.autograd.backward(lam["warp"] * loss_warp, inputs=list(self.g.parameters()), retain_graph=True)
        s_dec = extract_scores_inn(self.dac, self.f, y.detach())
        dec_loss = lam["bit"] * bit_loss(s_dec, signs, self.margin) + lam["leftover"] * m_out.pow(2).mean()
        torch.autograd.backward(dec_loss, inputs=list(self.f.parameters()), retain_graph=True)
        project = ("msspec", "loudness") if cfg.balance.get("project_conflicts", False) else ()
        raw_grads = self.balancer.backward(balanced, y0, total_norm=cfg.balance.norm, shares=shares,
                                           ref="wm", project=project)
        params = list(self.f.parameters()) + (list(self.g.parameters()) if self.g is not None else [])
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
        skipped = not torch.isfinite(grad_norm)
        if skipped:                         # never let one bad batch corrupt the weights
            print(f"step {self.step}: non-finite gradient (attack '{name}'), update skipped")
        else:
            self.opt.step()

        acc = bit_acc(s, bits)
        # Truly clean accuracy: the same clean batch decoded with no undo (logged steps only, to save time).
        # acc/none is measured after the (simulated) undo, so in Phase 2 it includes a phase-vocoder pass.
        acc_no_undo = None
        if name == "none" and self.step % cfg.train.log_every == 0:
            with torch.no_grad():
                acc_no_undo = bit_acc(extract_scores_inn(self.dac, self.f, x_wm), bits)
        phase_before = self.sched.phase
        clean_acc = acc if name == "none" else None
        self.sched.update(clean_acc)
        if phase_before == 1 and self.sched.phase == 2:
            self.start_warp_estimator()

        log = {f"loss/{k}": v.item() for k, v in {**wm_losses, **balanced}.items()}
        log.update({f"lambda/{k}": v for k, v in lam.items()})
        log.update({f"grad/{k}": v for k, v in raw_grads.items()})   # gradient size at y0 + cos_wm_<loss> (conflict)
        log.update({
            f"acc/{name}": acc,                          # after the undo (as trained)
            "snr_db": snr_db(x, x_wm.detach()),          # watermark + template
            "snr_wm_db": snr_db(x, y0.detach()),         # watermark only (what f controls)
            "grad/total_norm": grad_norm.item(),
            "skipped_step": int(skipped),
            "phase": self.sched.phase,
            "progress": self.sched.progress,
            "attack_prob": self.sched.attack_prob,
            "ramp_paused": int(self.sched.paused),
            "warp_handover": int(self.handover),
        })
        if acc_no_undo is not None:
            log["acc/none_no_undo"] = acc_no_undo        # clean, no undo (no phase-vocoder pass)
        return log

    # ------------------------------------------------------------ evaluation

    @torch.no_grad()
    def evaluate(self):
        cfg = self.cfg
        self.f.eval()
        x = next(self.val_data).to(self.dev)
        x_wm, _, bits, _, _ = self.watermark(x)
        log = {
            "eval/snr_db": snr_db(x, x_wm),
            "eval/audio_wm": wandb.Audio(x_wm[0, 0].cpu().numpy(), sample_rate=cfg.audio.sample_rate),
        }
        log["eval/clean_acc"] = bit_acc(extract_scores_inn(self.dac, self.f, x_wm), bits)

        # Warp estimator accuracy and handover.
        if self.g is not None:
            self.g.eval()
            t_err, p_err = [], []
            for name in ["none", "speed", "pitch", "stretch"]:
                y, tau, pitch, _ = (x_wm, 1.0, 0.0, None) if name == "none" else self.attacker.apply(name, x_wm, 1.0)
                log_tau, p, _ = self.g(y)
                t_err.append((log_tau - math.log(tau)).abs().mean().item())
                p_err.append((p - pitch).abs().mean().item())
            t_err, p_err = sum(t_err) / len(t_err), sum(p_err) / len(p_err)
            log.update({"eval/warp_time_err": t_err, "eval/warp_pitch_err": p_err})
            if not self.handover and t_err < cfg.warp.handover_time_err and p_err < cfg.warp.handover_pitch_err:
                self.handover = True
                print(f"step {self.step}: warp estimator handover")
        self.f.train()
        return log

    # ------------------------------------------------------------ checkpoints

    def save(self):
        os.makedirs(self.cfg.train.ckpt_dir, exist_ok=True)
        path = os.path.join(self.cfg.train.ckpt_dir, f"step{self.step}.pt")
        torch.save({
            "f": self.f.state_dict(),
            "g": self.g.state_dict() if self.g is not None else None,
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "balancer": self.balancer.state_dict(),
            "handover": self.handover,
            "step": self.step,
            "config": OmegaConf.to_container(self.cfg),
        }, path)
        print(f"saved {path}")

    def load(self, path):
        ckpt = torch.load(path, map_location=self.dev)
        self.f.load_state_dict(ckpt["f"])
        if ckpt["g"] is not None:
            self.start_warp_estimator()
            self.g.load_state_dict(ckpt["g"])
        self.opt.load_state_dict(ckpt["opt"])
        self.sched.load_state_dict(ckpt["sched"])
        self.balancer.load_state_dict(ckpt["balancer"])
        self.handover, self.step = ckpt["handover"], ckpt["step"]

    # ------------------------------------------------------------ loop

    def run(self):
        cfg = self.cfg
        if cfg.train.resume:
            self.load(cfg.train.resume)
        self.f.train()
        while self.step < cfg.train.steps:
            self.step += 1
            log = self.train_step(next(self.train_data).to(self.dev))
            if self.step % cfg.train.eval_every == 0:
                log.update(self.evaluate())
            if self.step % cfg.train.log_every == 0 or "eval/clean_acc" in log:
                wandb.log(log, step=self.step)
            if self.step % cfg.train.print_every == 0:
                acc = next(f"{k[4:]} {v:.2f}" for k, v in log.items() if k.startswith("acc/"))
                print(f"step {self.step} | phase {self.sched.phase} | acc {acc} | bit {log['loss/bit']:.3f} "
                      f"| snr_wm {log['snr_wm_db']:.1f} dB | wm share {log['lambda/share_wm']:.2f}", flush=True)
            if "eval/clean_acc" in log:
                print(f"step {self.step} | eval clean {log['eval/clean_acc']:.3f}", flush=True)
            if self.step % cfg.train.save_every == 0:
                self.save()
        self.save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("overrides", nargs="*", help="e.g. exp_name=run1 train.lr=3e-4")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    # results/<exp_name>/: refuse to overwrite another run's checkpoints unless resuming.
    exp_dir, ckpt_dir = Path(cfg.exp_dir), Path(cfg.train.ckpt_dir)
    if not cfg.train.resume and any(ckpt_dir.glob("*.pt")):
        sys.exit(f"{ckpt_dir} already has checkpoints. Use a new exp_name, or set train.resume to continue.")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, exp_dir / "config.yaml")
    print(f"experiment folder: {exp_dir}")

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    wandb.init(entity=cfg.wandb.entity, project=cfg.wandb.project, name=cfg.wandb.name,
               dir=cfg.wandb.dir, mode=cfg.wandb.mode, config=OmegaConf.to_container(cfg))
    Trainer(cfg).run()


if __name__ == "__main__":
    main()
