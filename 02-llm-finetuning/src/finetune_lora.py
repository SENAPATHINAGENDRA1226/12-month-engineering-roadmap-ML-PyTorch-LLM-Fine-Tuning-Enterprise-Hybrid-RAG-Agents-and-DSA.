"""PEFT LoRA setup template; connect it to a dataset and Trainer to train."""

from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM


def build_lora_model(
    model_name: str = "Qwen/Qwen2.5-1.5B",
) -> tuple[PeftModel, LoraConfig]:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
    )
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    return get_peft_model(model, config), config


if __name__ == "__main__":
    lora_model, _ = build_lora_model()
    lora_model.print_trainable_parameters()
    print("Attach a tokenized dataset and training loop to start fine-tuning.")
