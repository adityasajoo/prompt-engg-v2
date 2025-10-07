# test_datasets.py
from datasets import load_dataset

datasets_to_test = {
    # "cnn_dailymail": {"name": "abisee/cnn_dailymail", "config": "3.0.0", "split": "test"},
    # "samsum": {"name": "knkarthick/samsum", "config": None, "split": "test"},
    "billsum": {
            "name": "billsum",
            "config": None,
            "split": "test"
        }
    }

for ds_name, ds_config in datasets_to_test.items():
    print(f"\n{'='*60}")
    print(f"Testing: {ds_name}")
    print('='*60)
    
    try:
        dataset = load_dataset(
            ds_config["name"],
            ds_config.get("config"),
            split=ds_config["split"]
        )
        
        print(f"✓ Loaded successfully")
        print(f"  Size: {len(dataset)} samples")
        print(f"  Features: {dataset.features.keys()}")
        
        # Show first example
        sample = dataset[0]
        print(f"\nFirst example:")
        for key, value in sample.items():
            if isinstance(value, str):
                preview = value[:200] + "..." if len(value) > 200 else value
                print(f"  {key}: {preview}")
        
    except Exception as e:
        print(f"✗ Failed: {e}")