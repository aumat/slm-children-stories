# Fixed evaluation prompts, used consistently across all models/runs
# so results are reproducible and comparable.

EVAL_PROMPTS = [
    "Once upon a time,",
    "Lily and her mom went to the park.",
    "The little dog was sad because",
    "One sunny morning, a boy named Tim",
    "In a small house near the forest,",
    "The cat wanted to find her lost toy.",
    "Sara had a big red ball.",
    "Deep in the woods, a rabbit named Max",
    "It was raining outside, so the children",
    "The old man had a magic garden.",
    "Every day, the little bird flew to",
    "Ben found a strange box in his backyard.",
    "The three friends decided to build a fort.",
    "Grandma told a story about a brave knight.",
    "The puppy chased its tail all afternoon.",
    "On the first day of school, Mia felt",
    "A tiny mouse lived inside the old clock.",
    "The children went to the beach to collect",
    "Once there was a king who loved cake.",
    "The little girl planted a seed in her garden.",
]

if __name__ == "__main__":
    print(f"{len(EVAL_PROMPTS)} evaluation prompts defined.")
