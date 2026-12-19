import pytest
import torch

from habitat.gpu import Broker, ModelHost
from modulo.layers import decoder_layers

peft = pytest.importorskip("peft")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

IDS = torch.tensor([[1, 2, 3, 4, 5]])


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg).eval()


def make_adapter(path, seed):
    base = tiny()
    torch.manual_seed(seed)
    m = peft.get_peft_model(base, peft.LoraConfig(r=2, target_modules=["q_proj", "v_proj"],
                                                     init_lora_weights=False))
    m.save_pretrained(path)
    return path


@pytest.fixture
def host():
    return ModelHost("tiny", loader=lambda: (tiny(), None))


def logits(model):
    with torch.no_grad():
        return model(IDS).logits


def test_adapters_per_agent(host, tmp_path):
    a1, a2 = make_adapter(tmp_path / "a1", 1), make_adapter(tmp_path / "a2", 2)
    with host.adapter("base-agent", None, None) as m:
        base = logits(m)
    with host.adapter("ash", "run1", a1) as m:
        ash = logits(m)
        assert decoder_layers(m) is host.base.model.layers
    with host.adapter("birch", "run1", a2) as m:
        birch = logits(m)
    with host.adapter("base-agent", None, None) as m:
        assert torch.allclose(logits(m), base)  # adapters off for an agent without one
    assert not torch.allclose(ash, base) and not torch.allclose(ash, birch)
    with host.adapter("ash", "run1", a1) as m:
        assert torch.allclose(logits(m), ash)


def test_new_run_replaces_old_adapter(host, tmp_path):
    a1, a2 = make_adapter(tmp_path / "a1", 1), make_adapter(tmp_path / "a2", 2)
    with host.adapter("ash", "run1", a1):
        pass
    with host.adapter("ash", "run2", a2) as m:
        assert set(m.peft_config) == {"ash__run2"}


def test_model_switch_unloads_adapters_and_tokenizer(tmp_path):
    loaded = []

    def loader(name):
        loaded.append(name)
        return tiny(), f"tokenizer:{name}"

    host = ModelHost("stock", loader_factory=loader)
    adapter = make_adapter(tmp_path / "stock-adapter", 1)
    with host.adapter("ash", "old", adapter):
        pass
    assert host._adapters
    host.select_model("llama")
    assert not host.loaded and host.tokenizer is None and not host._adapters
    with host.adapter("birch", None, None):
        assert host.tokenizer == "tokenizer:llama"
    host.select_model("stock")
    with host.adapter("ash", None, None):
        assert not host._adapters
    assert loaded == ["stock", "llama", "stock"]


def test_training_unloads_and_next_job_reloads(host):
    broker = Broker(host)
    states = []
    broker._on_state = states.append
    broker.run_sync("thinking:ash", host.load)
    gen = host.generation

    def job():
        assert not host.loaded
        return {"ok": True}
    assert broker.run_sync("training", broker.train, [("ash", job), ("birch", lambda: 1 / 0)])[0] == {"ok": True}
    assert "training:ash" in states and "training:birch" in states
    with host.adapter("ash", None, None):
        pass
    assert host.generation == gen + 1
    broker.shutdown()


def test_jobs_never_overlap(host):
    import time
    broker = Broker(host)
    running, overlaps = [], []

    def job():
        if running:
            overlaps.append(1)
        running.append(1)
        time.sleep(0.02)
        running.pop()
    futures = [broker._pool.submit(broker._wrap, "x", job) for _ in range(5)]
    [f.result() for f in futures]
    assert not overlaps
    broker.shutdown()


def test_hf_loader_quanto_int4_cpu_steerable(tmp_path):
    pytest.importorskip("optimum.quanto")
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast
    from habitat.gpu import hf_loader

    model_dir = tmp_path / "tiny-qwen2"
    tiny().save_pretrained(model_dir)
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(BPE(vocab={"<unk>": 0, "<s>": 1, "</s>": 2}, merges=[])))
    tok.save_pretrained(model_dir)

    model, _ = hf_loader(str(model_dir), dtype="quanto-int4", device_map="cpu")
    layers = decoder_layers(model)
    assert len(layers) == 2
    fired = []
    handle = layers[0].register_forward_hook(lambda _mod, _inp, out: fired.append(out))
    try:
        out = logits(model)
    finally:
        handle.remove()
    assert out.shape == (1, 5, 64)
    assert len(fired) == 1
