import flax.nnx as nnx
import jax

import openpi.models.pi0_config as _pi0_config


def _get_frozen_state(config: _pi0_config.Pi0Config) -> nnx.State:
    abstract_model = nnx.eval_shape(config.create, jax.random.key(0))

    freeze_filter = config.get_freeze_filter()
    return nnx.state(abstract_model, nnx.All(nnx.Param, freeze_filter)).flat_state()


def test_pi05_full_finetune():
    config = _pi0_config.Pi0Config(pi05=True)
    state = _get_frozen_state(config)
    assert len(state) == 0


def test_pi05_gemma_lora():
    config = _pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora"
    )
    state = _get_frozen_state(config)
    assert len(state) == 9
    assert all("lora" not in part for path in state for part in path)
    assert all("llm" in p for p in state)
    assert all("_1" not in part for path in state for part in path)


def test_pi05_action_expert_lora():
    config = _pi0_config.Pi0Config(
        pi05=True,
        action_expert_variant="gemma_300m_lora"
    )
    state = _get_frozen_state(config)
    # Pi05 replaces three norm scales with kernel/bias pairs: 8 + 3 tensors.
    assert len(state) == 11
    assert all("lora" not in part for path in state for part in path)
    assert all("llm" in p for p in state)
    # all frozen params should have _1 in their path since it's the action expert.
    assert all(any("_1" in p for p in path) for path in state)


def test_pi05_all_lora():
    config = _pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora"
    )
    state = _get_frozen_state(config)
    # sum of gemma_lora and action_expert_lora's frozen params.
    assert len(state) == 20
    assert all("lora" not in part for path in state for part in path)
    assert all("llm" in p for p in state)
