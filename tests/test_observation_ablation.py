import random
from types import SimpleNamespace
import numpy as np
import pytest
gym = pytest.importorskip("gymnasium")
from yane.benchmarks.auto_gym import _action_decoder, run_case
from yane.benchmarks.observation_ablation import compare_observations

class AlternatingEnv:
    def reset(self, *, seed):
        self.counter = 0
        return [0.], {}
    def step(self, action):
        reward = float(action == self.counter % 2)
        self.counter += 1
        return [float(self.counter % 2)], reward, False, self.counter == 4, {}

class Policy:
    def __init__(self, mode):
        self.mode = mode
        self.counter = 0
    def reset(self):
        self.counter = 0
    def forward(self, obs):
        a = int(obs[0]) if self.mode == "observed" else (self.counter % 2 if self.mode == "recurrent" else 0)
        self.counter += 1
        return [1. - a, float(a)]

@pytest.mark.parametrize("mode,live,frozen,diffs",[
    ("observed",4,2,2),("recurrent",4,4,0),("fixed",2,2,0)])
def test_practical_and_counterfactual_observation_effect(mode,live,frozen,diffs):
    g=Policy(mode)
    g.counter=99
    before=random.getstate()
    npbefore=np.random.get_state()
    _,decode=_action_decoder(gym.spaces.Discrete(2))
    r=compare_observations(AlternatingEnv(),12,10,list,decode,g)
    assert r == dict(seed=12,live_reward=live,frozen_reward=frozen,live_steps=4,frozen_steps=4,action_disagreements=diffs)
    assert g.counter==99
    assert random.getstate()==before
    assert np.array_equal(np.random.get_state()[1],npbefore[1])

def test_frozen_trajectory_can_end_at_different_step():
    class EarlyEnd(AlternatingEnv):
        def step(self,action):
            obs,r,term,trunc,info=super().step(action)
            return obs,r,term or r==0,trunc,info
    _,decode=_action_decoder(gym.spaces.Discrete(2))
    r=compare_observations(EarlyEnd(),12,10,list,decode,Policy("observed"))
    assert r["live_steps"]==4 and r["frozen_steps"]==2
    assert r["action_disagreements"]==2

@pytest.mark.parametrize("env_id",["CartPole-v1","Pendulum-v1"])
def test_opt_in_keeps_evaluation_budget_and_uses_holdout_seeds(env_id,tmp_path,monkeypatch):
    from yane.util import logger
    monkeypatch.setattr(logger,"log_root",tmp_path)
    row=run_case(env_id,103,train_seconds=None,train_evaluations=17,max_steps=30,holdouts=2,warmup=5,observation_ablation=True)
    assert row["training_calls"]==17 and row["profiling_calls"]==10
    assert row["fitness_calls"]==27
    assert set(row["episode_steps"])=={"training","profiling","heldout","random"}
    assert 0<row["episode_steps"]["training"]<=17*30
    assert 0<row["episode_steps"]["profiling"]<=10*30
    ab=row["observation_ablation"]
    assert [r["seed"] for r in ab["episodes"]]==row["holdout_seeds"]
    assert ab["same_trajectory_steps"]==sum(r["live_steps"] for r in ab["episodes"])
    assert 0<=ab["same_trajectory_disagreements"]<=ab["same_trajectory_steps"]
    assert ab["mean_live_minus_frozen"]==pytest.approx(ab["greedy_live_mean"]-ab["greedy_frozen_mean"])

def test_default_does_not_add_diagnostic_metrics(tmp_path,monkeypatch):
    from yane.util import logger
    monkeypatch.setattr(logger,"log_root",tmp_path)
    row=run_case("CartPole-v1",103,train_seconds=None,train_evaluations=17,max_steps=30,holdouts=2,warmup=5)
    assert "episode_steps" not in row and "observation_ablation" not in row

def test_noise_disabled_only_on_copies():
    class NoisePolicy(Policy):
        def __init__(self):
            super().__init__("fixed")
            self.noise = True
        def set_probabilistic(self, enabled=True):
            self.noise=enabled
        def forward(self,obs):
            assert not self.noise
            return super().forward(obs)
    g=NoisePolicy()
    _,decode=_action_decoder(gym.spaces.Discrete(2))
    r=compare_observations(AlternatingEnv(),12,10,list,decode,g)
    assert r["action_disagreements"]==0 and g.noise

def test_continuous_action_tolerance():
    class Continuous:
        def reset(self):
            pass
        def forward(self,obs):
            return [.5+1e-8*obs[0]]
    class ContinuousEnv(AlternatingEnv):
        def step(self,action):
            self.counter+=1
            return [float(self.counter%2)],0.,False,self.counter==4,{}
    _,decode=_action_decoder(gym.spaces.Box(-1.,1.,shape=(1,),dtype=np.float32))
    r=compare_observations(ContinuousEnv(),12,10,list,decode,Continuous())
    assert r["action_disagreements"]==0 and r["live_steps"]==4
