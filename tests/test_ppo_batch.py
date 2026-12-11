from types import SimpleNamespace
import numpy as np
import pytest

from neural_snake.ppo_batch import BUFFER_FIELDS, compact_rollout, minibatch_size, optimize_rollout
from neural_snake.network import detach_environment


@pytest.mark.parametrize("used,expected",[(1,1),(2,2),(3,3),(5,5),(32,32),(64,64),(65,63),(129,63)])
def test_effective_minibatches(used,expected):
    assert minibatch_size(64,used)==expected


def test_compaction_releases_unused_memory_and_preserves_values():
    arrays={key:np.arange(32) for key in BUFFER_FIELDS}
    buffer=SimpleNamespace(buffer_size=32,pos=5,full=False,**arrays)
    assert compact_rollout(buffer)==5
    assert buffer.full and buffer.pos==buffer.buffer_size==5
    for key in BUFFER_FIELDS:
        assert not np.shares_memory(arrays[key],getattr(buffer,key))
        np.testing.assert_array_equal(getattr(buffer,key),arrays[key][:5])


def test_optimizer_settings_restored_even_on_error():
    seen=[]
    model=SimpleNamespace(batch_size=64,n_epochs=10,rollout_buffer=SimpleNamespace(full=True,buffer_size=32))
    def train():
        seen.append((model.batch_size,model.n_epochs))
        raise RuntimeError("optimizer failure")
    model.train=train
    with pytest.raises(RuntimeError,match="optimizer failure"):
        optimize_rollout(model,max_epochs=5)
    assert seen==[(32,5)]
    assert (model.batch_size,model.n_epochs)==(64,10)


def test_environment_cleanup_even_on_close_error():
    def close():
        raise RuntimeError("close failure")
    env=SimpleNamespace(close=close)
    model=SimpleNamespace(env=env,get_env=lambda:env,rollout_buffer=object(),
                          _last_obs=object(),_last_episode_starts=object())
    with pytest.raises(RuntimeError,match="close failure"):
        detach_environment(model)
    assert model.env is model.rollout_buffer is model._last_obs is model._last_episode_starts is None
