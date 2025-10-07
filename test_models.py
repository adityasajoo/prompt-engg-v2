from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoConfig
import torch

models_to_test = [
    "openai/gpt-oss-20b",
    "xai-org/grok-2",
    "facebook/bart-large-cnn",
    "google/pegasus-large"
]

print("Testing model availability on Windows PC...\n")

for model_name in models_to_test:
    print(f"{'='*60}")
    print(f"Testing: {model_name}")
    print(f"{'='*60}")
    
    try:
        print("  [1/3] Loading config...")
        config = AutoConfig.from_pretrained(model_name)
        print(f"  ✓ Config loaded: {config.model_type}")
        
        print("  [2/3] Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(f"  ✓ Tokenizer loaded")
        
        print("  [3/3] Loading model...")
        if config.model_type in ['t5', 'mt5', 'bart', 'mbart', 'pegasus']:
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="cpu"  # Test on CPU first
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="cpu",
                load_in_8bit=False  # Disable for test
            )
        print(f"  ✓ Model loaded successfully")
        print(f"  ✓ {model_name} is AVAILABLE AND WORKING\n")
        
        del model, tokenizer, config
        torch.cuda.empty_cache()
        
    except Exception as e:
        print(f"  ✗ FAILED: {str(e)[:200]}\n")

print("\n" + "="*60)
print("Test Complete")
print("="*60)