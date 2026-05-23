# optimize_intent.py — Run once to bootstrap-optimize the detector

from intent_dspy import configure_dspy_lm, optimize_intent_detector, TRAINSET

if __name__ == "__main__":
    # 1. Configure the LM
    configure_dspy_lm()

    # 2. Run optimization (saves to optimized_intent_detector.json)
    optimized = optimize_intent_detector(
        trainset=TRAINSET,
        save_path="optimized_intent_detector.json",
    )

    # 3. Quick sanity test
    result = optimized(
        query="How many merges are pending?",
        chat_history="",
        metadata_context="<your_schema_here>",
    )
    print(f"Test result: {result}")