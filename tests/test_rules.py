"""The training and evaluation rules behind the published numbers, each against a hand calculation or a scripted environment."""
import copy
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

import eval_gap
import export_onnx
import train
from so_arm100_rl.ppo import PPO, Config, FrozenPolicy, Throughput
from so_arm100_sim.dr import DRConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "kaggle"))
import run_seeds  # noqa: E402


# --- the PPO update, written a second time ---------------------------------------------------------------------------------

def update_by_hand(ppo, obs, act, logp, adv, ret, val):
    """One clipped-PPO update from the formulas: normal log-density, two-sided clip, clipped value loss, Adam."""
    c, net = ppo.cfg, copy.deepcopy(ppo.agent)
    opt = torch.optim.Adam(net.parameters(), lr=c.lr, eps=1e-5)
    n, size, order, kls, epochs = len(obs), len(obs) // c.num_minibatches, np.arange(len(obs)), [], 0
    clip_used = value_clip_used = grad_clip_used = False
    for _ in range(c.update_epochs):
        if c.target_kl and kls and sum(kls[-1]) / len(kls[-1]) > c.target_kl:
            break
        np.random.shuffle(order)
        kls.append([])
        for part in order.reshape(-1, size):
            mu, log_sd = net.mu(obs[part]), net.log_std
            new = (-0.5 * ((act[part] - mu) / log_sd.exp()) ** 2 - log_sd - 0.5 * math.log(2 * math.pi)).sum(1)
            r = (new - logp[part]).exp()
            a = (adv[part] - adv[part].mean()) / (adv[part].std() + 1e-8)
            policy = torch.where(a > 0, r.clamp(max=1 + c.clip_coef), r.clamp(min=1 - c.clip_coef)) * a
            v = net.critic(obs[part])[:, 0]
            plain, near = (v - ret[part]) ** 2, (val[part] + (v - val[part]).clamp(-c.clip_coef, c.clip_coef) - ret[part]) ** 2
            entropy = (log_sd + 0.5 * math.log(2 * math.pi * math.e)).sum()
            loss = -policy.mean() + c.vf_coef * 0.5 * torch.maximum(plain, near).mean() - c.ent_coef * entropy
            opt.zero_grad()
            loss.backward()
            norm = math.sqrt(sum(float((p.grad ** 2).sum()) for p in net.parameters()))
            for p in net.parameters():
                p.grad *= min(1.0, c.max_grad_norm / (norm + 1e-6))
            opt.step()
            kls[-1].append(float((r - 1 - (new - logp[part])).mean()))
            clip_used |= bool(((r - 1).abs() > c.clip_coef).any())
            value_clip_used |= bool((near > plain).any())
            grad_clip_used |= norm > c.max_grad_norm
        epochs += 1
    return net, epochs, kls, clip_used and value_clip_used and grad_clip_used


def one_update(**settings):
    torch.manual_seed(1)
    ppo = PPO(Config(hidden=16, num_envs=4, num_steps=16, num_minibatches=4, lr=3e-3, ent_coef=0.05, **settings), 5, 2)
    obs, noise = torch.randn(64, 5), torch.randn(64, 2)
    with torch.no_grad():
        act, logp, _, val = ppo.agent.act(obs)
    batch = (obs, act, logp + 0.3 * noise[:, 0], torch.randn(64) * 2 + 1, val + torch.randn(64) * 3, val + 0.5 * noise[:, 1])
    np.random.seed(2)
    net, epochs, kls, every_branch = update_by_hand(ppo, *batch)
    np.random.seed(2)
    stats = ppo.update(*(x.reshape(16, 4, *x.shape[1:]) for x in batch))
    return ppo, stats, net, epochs, kls, every_branch


def test_update_equals_the_formulas():
    ppo, stats, net, _, kls, every_branch = one_update(update_epochs=3)
    assert every_branch         # ratio clip, value clip and gradient clip all acted
    for (name, p), q in zip(ppo.agent.named_parameters(), net.parameters()):
        assert torch.allclose(p, q, atol=2e-6), name
    assert stats["approx_kl"] == pytest.approx(np.mean(kls), abs=1e-6)


def test_target_kl_looks_at_the_last_epoch():
    means = [np.mean(k) for k in one_update(update_epochs=8)[4]]
    first_over = next(i for i, m in enumerate(means) if m > 1.3 * means[0])     # a later epoch passes a limit the first did not
    assert first_over > 0
    _, stats, _, epochs, _, _ = one_update(update_epochs=8, target_kl=1.3 * means[0])
    assert stats["epochs"] == epochs == first_over + 1 < 8


def test_learning_rate_falls_from_the_schedule_start_and_survives_a_checkpoint(tmp_path):
    ppo = PPO(Config(hidden=8, lr=1e-3), 5, 2)
    ppo.schedule_start_step, ppo.global_step = 1000, 1500
    ppo.save(tmp_path / "c.pt")
    for p in (ppo, PPO.load(tmp_path / "c.pt")[0]):
        assert p.set_lr(3000) == pytest.approx(0.75e-3)         # 500 of 2000 steps used
        assert p.opt.param_groups[0]["lr"] == pytest.approx(0.75e-3)


def test_frozen_policy_does_not_learn_statistics():
    ppo = PPO(Config(hidden=8), 5, 2)
    ppo.norm.update(np.random.default_rng(0).normal(size=(50, 5)))
    policy = FrozenPolicy(ppo.agent, ppo.norm)
    policy.norm.update(np.full((50, 5), 9.0))
    assert np.array_equal(policy.norm.mean, ppo.norm.mean) and policy.norm.count == 50


def test_throughput_warns_below_80_percent_of_the_first_updates():
    for last, warned in ((790, True), (810, False)):
        t = Throughput()
        for steps in [1000] * 5 + [last] * 3:
            t.record(steps, 1.0)
        assert (t.check() is not None) is warned and t.warned is warned


# --- the rollout loop on a scripted environment ----------------------------------------------------------------------------

class ScriptedVec:
    """Two envs, reward 1 per step. Step 1: env 0 hits the step limit. Step 2: env 1 succeeds. Step 3: env 0 does both."""
    ENDS = {1: (0, False, True), 2: (1, True, False), 3: (0, True, True)}       # step: env, terminated, truncated
    made = []

    def __init__(self, **kw):
        self.kw, self.t, self.actions = kw, 0, []
        ScriptedVec.made.append(self)

    def _obs(self):
        return {"state": np.random.default_rng(self.t).normal(5.0, 2.0, (2, 25)).astype(np.float32)}

    def reset(self):
        return self._obs()

    def step(self, action):
        self.actions.append(np.array(action))
        done, infos = np.zeros(2, bool), [{}, {}]
        if self.t % 4 in self.ENDS:
            i, term, trunc = self.ENDS[self.t % 4]
            done[i] = True
            infos[i] = {"terminated": term, "truncated": trunc, "success_ever": self.kw["task"].startswith("reach"),
                        "terminal_obs": {"state": np.zeros(25, np.float32)}}
        self.t += 1
        return self._obs(), np.ones(2), done, infos

    def close(self):
        pass


@pytest.fixture
def scripted(monkeypatch):
    ScriptedVec.made = []
    monkeypatch.setattr(train, "VecEnv", ScriptedVec)
    monkeypatch.setattr(train, "evaluate_mean_action", lambda *a, **k: (0.0, 0.0))
    return monkeypatch


def small(out, **kw):
    return Config(**{**dict(task="lift", curriculum=False, hidden=8, num_envs=2, num_steps=4, total_steps=8, update_epochs=1,
                            num_minibatches=1, eval_every=100, ckpt_every=100, out=str(out)), **kw})


def test_only_the_step_limit_is_bootstrapped(scripted, tmp_path):
    seen, gae = [], train.compute_gae
    scripted.setattr(train, "compute_gae", lambda rew, val, done, *a: seen.append((rew.clone(), done.clone())) or gae(rew, val, done, *a))
    scripted.setattr(PPO, "value_of", lambda self, x: torch.full(np.shape(x)[:-1], 10.0))
    train.train(small(tmp_path, gamma=0.9), verbose=False)
    rew, done = seen[0]
    assert rew.numpy() == pytest.approx(np.array([[1, 1], [1 + 0.9 * 10, 1], [1, 1], [1, 1]]))      # success ends without a future
    assert done.tolist() == [[0, 0], [1, 0], [0, 1], [1, 0]]


def test_the_bench_gets_clipped_actions_and_one_scene_block_per_seed(scripted, tmp_path):
    train.train(small(tmp_path, init_log_std=2.0, seed=3), verbose=False)
    sent = np.abs(ScriptedVec.made[0].actions)
    assert sent.max() == 1.0 and (sent < 1).any()
    assert ScriptedVec.made[0].kw["seed"] == 3000


def test_init_from_starts_with_the_weights_and_statistics_of_the_other_policy(scripted, tmp_path):
    torch.manual_seed(99)           # not the seed of the new run, whose own first weights must not pass
    src = PPO(Config(hidden=8), 25, 6)
    src.norm.update(np.random.default_rng(0).normal(size=(64, 25)))
    src.save(tmp_path / "src.pt", {"curriculum": {}})
    before, update = [], PPO.update
    scripted.setattr(PPO, "update", lambda self, *a: before.append(copy.deepcopy(self.agent.state_dict())) or update(self, *a))
    train.train(small(tmp_path / "run", init_from=str(tmp_path / "src.pt")), verbose=False)
    for k, v in src.agent.state_dict().items():
        assert torch.equal(before[0][k], v), k
    run, _ = PPO.load(tmp_path / "run" / "policy.pt", restore_rng=False)
    assert run.norm.count == 64 + 8


def test_promotion_restarts_the_schedule(scripted, tmp_path):
    s = train.train(small(tmp_path, task="push", curriculum=True, window=2, total_steps=24), verbose=False)
    assert [v.kw["task"] for v in ScriptedVec.made] == ["reach:red", "push:red"] and s["final_stage"] == "push"
    run, _ = PPO.load(tmp_path / "ckpt.pt", restore_rng=False)
    assert run.schedule_start_step == 8         # promoted in the first rollout of 4 steps x 2 envs


def test_policy_file_is_the_last_policy(scripted, tmp_path):
    train.train(small(tmp_path, total_steps=24, eval_every=2), verbose=False)       # last evaluation at step 16
    policy, last = (PPO.load(tmp_path / f, restore_rng=False)[0] for f in ("policy.pt", "ckpt.pt"))
    assert policy.global_step == last.global_step == 24
    assert all(torch.equal(a, b) for a, b in zip(policy.agent.parameters(), last.agent.parameters()))


def test_log_evaluation_counts_a_success_at_any_time(monkeypatch):
    class Env:
        def __init__(self, *a, **k): self.n = 0
        def reset(self, seed): return {"state": np.zeros(25, np.float32)}
        def close(self): pass

        def step(self, action):     # the cube was up, then came down before the step limit
            self.n += 1
            return {"state": np.zeros(25, np.float32)}, 0.5, self.n % 2 == 0, {"success_ever": True, "terminated": False}

    monkeypatch.setattr(train, "ArmEnv", Env)
    assert train.evaluate_mean_action(PPO(Config(hidden=8), 25, 6), "lift:red", 3) == (1.0, 1.0)


# --- held-out evaluation ---------------------------------------------------------------------------------------------------

def test_each_cell_runs_its_own_physics_on_all_seeds(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(eval_gap, "evaluate", lambda factory, task, **kw: calls.append((task, kw)))
    PPO(Config(hidden=8), 25, 6).save(tmp_path / "p.pt")
    for physics in ("heavy", "dr"):
        eval_gap.run_cell(str(tmp_path / "p.pt"), "lift", "red", physics, 100, 5)
    (task, heavy), (_, dr) = calls
    assert task == "lift:red" and heavy["physics"] == "heavy" and "dr" not in heavy
    assert dr["dr"] == DRConfig() and "physics" not in dr
    assert all(k["seeds"] == (0, 1, 2, 3, 4) and k["n_episodes"] == 100 for k in (heavy, dr))


def test_cells_are_stored_under_their_own_name(monkeypatch):
    row = lambda *a: {"success_rate": len(a[3]) / 10, "success_std": 0.0, "wall_s": 0.0, "physics": a[3]}
    stored = {}
    monkeypatch.setattr(eval_gap, "run_cell", row)
    monkeypatch.setattr(eval_gap, "format_gap_table", lambda r: "")
    monkeypatch.setattr(eval_gap, "save_json", lambda path, out: stored.update(out))
    monkeypatch.setattr(sys, "argv", ["eval_gap.py", "--ckpt", "x", "--tag", "t"])
    eval_gap.main()
    assert len(stored["cells"]) == 9 and all(name == r["physics"] for name, r in stored["cells"].items())


# --- ONNX export -----------------------------------------------------------------------------------------------------------

def test_export_clips_the_action_and_reports_the_largest_difference(tmp_path):
    torch.manual_seed(0)
    ppo = PPO(Config(hidden=8), 25, 6)
    with torch.no_grad():
        ppo.agent.mu[-1].weight *= 300
    path = str(tmp_path / "p.onnx")
    model, _ = export_onnx.export(ppo.agent, ppo.norm, path, 25)
    assert export_onnx.verify(model, path, 25, n=50)[0] < 1e-5
    x = np.random.default_rng(0).normal(0, 2, (50, 25)).astype(np.float32)      # the inputs verify() draws
    session = export_onnx.verify(model, path, 25, n=1)[1]
    old = np.concatenate([session.run(None, {"obs": r[None]})[0] for r in x])
    assert np.abs(old).max() == 1.0 and (np.abs(old) < 1).any()
    with torch.no_grad():
        ppo.agent.mu[-1].bias += 0.1            # the file no longer belongs to the model
        new = model(torch.from_numpy(x)).numpy()
    assert export_onnx.verify(model, path, 25, n=50)[0] == pytest.approx(np.abs(new - old).max(), abs=1e-6)


@pytest.mark.parametrize("difference, wrong", [(1e-6, False), (1e-3, True)])
def test_a_wrong_export_fails_the_command(monkeypatch, tmp_path, difference, wrong):
    PPO(Config(hidden=8), 25, 6).save(tmp_path / "p.pt")
    monkeypatch.setattr(export_onnx, "verify", lambda *a: (difference, None))
    monkeypatch.setattr(export_onnx, "latency", lambda *a: {"p50_ms": 0.0, "p99_ms": 0.0, "n": 0})
    monkeypatch.setattr(sys, "argv", ["export_onnx.py", "--ckpt", str(tmp_path / "p.pt"), "--out", str(tmp_path / "p.onnx"),
                                      "--save", str(tmp_path / "r.json")])
    if wrong:
        with pytest.raises(SystemExit) as stop:
            export_onnx.main()
        assert stop.value.code == 1
    else:
        export_onnx.main()
    assert json.loads((tmp_path / "r.json").read_text())["verified"] is not wrong


# --- the training-seed runner ----------------------------------------------------------------------------------------------

def test_runner_evaluates_each_arm_and_knows_an_unfinished_run(tmp_path):
    a = run_seeds.parse(["--seeds", "2", "--out", str(tmp_path)])
    for arm in run_seeds.ARMS:
        cmd = run_seeds.command(str(tmp_path), f"eval_{arm}_s2", a)
        assert cmd[cmd.index("--ckpt") + 1] == f"runs/{arm}_s2/policy.pt" and cmd[-1] == f"seeds_{arm}_s2"
    run = tmp_path / "runs" / "nom20_s2"
    run.mkdir(parents=True)
    for finished in (False, True):
        (run / "summary.json").write_text(json.dumps({"finished": finished}))
        assert run_seeds.is_done(str(tmp_path), "train_nom20_s2") is finished


def test_runner_continues_from_the_newest_checkpoint_that_loads(tmp_path):
    for t, name in ((1000, "policy.pt"), (2000, "ckpt.pt")):
        torch.save({}, tmp_path / name)
        os.utime(tmp_path / name, (t, t))
    assert run_seeds.readable_checkpoint(str(tmp_path)) == str(tmp_path / "ckpt.pt")
    (tmp_path / "ckpt.pt").write_bytes(b"half a file")
    assert run_seeds.readable_checkpoint(str(tmp_path)) == str(tmp_path / "policy.pt")
