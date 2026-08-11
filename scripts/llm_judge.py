import json
import os
import time

from openai import OpenAI

EVAL_DIR = "/home/umaak/projects/slm_children_stories/eval_results"
MODELS = ["tiny-1m", "tiny-5m"]
JUDGE_MODEL = "gpt-4o-mini"  # cheap, fast, good enough as a judge for this scale

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

RUBRIC_PROMPT = """You are evaluating a short story written by a small AI language model \
trained specifically to write simple children's stories (similar in spirit to bedtime stories \
for a 4-6 year old). The prompt that was given to the model, and the resulting completion, \
are below.

Rate the completion on three dimensions, each from 1 (very poor) to 10 (excellent):

1. Grammar: Is the sentence structure, punctuation, and word usage correct?
2. Creativity: Is the story original, engaging, or imaginative, given the constraints of a \
simple children's story?
3. Consistency: Does the story stay logically coherent -- do characters, objects, and events \
stay consistent, without contradictions or nonsensical jumps?

Prompt: {prompt}
Completion: {completion}

Respond with ONLY a JSON object in this exact format, no other text:
{{"grammar": <int 1-10>, "creativity": <int 1-10>, "consistency": <int 1-10>, "brief_reason": "<one short sentence>"}}
"""


def judge_one(prompt, completion, retries=3):
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[
                    {"role": "user", "content": RUBRIC_PROMPT.format(prompt=prompt, completion=completion)}
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content
            return json.loads(content)
        except Exception as e:
            print(f"    retry {attempt+1}/{retries} after error: {e}")
            time.sleep(2 * (attempt + 1))
    return {"grammar": None, "creativity": None, "consistency": None, "brief_reason": "FAILED"}


def main():
    all_results = {}

    for model_name in MODELS:
        with open(f"{EVAL_DIR}/{model_name}_completions.json") as f:
            completions = json.load(f)

        print(f"Judging {model_name} ({len(completions)} completions) ...")
        scored = []
        for c in completions:
            scores = judge_one(c["prompt"], c["completion"])
            scored.append({**c, **scores})
            print(f"  [{model_name}] id={c['id']} grammar={scores['grammar']} "
                  f"creativity={scores['creativity']} consistency={scores['consistency']}")

        out_path = f"{EVAL_DIR}/{model_name}_judged.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(scored, f, indent=2, ensure_ascii=False)
        print(f"Saved -> {out_path}\n")

        valid = [s for s in scored if s["grammar"] is not None]
        avg = {
            "grammar": sum(s["grammar"] for s in valid) / len(valid),
            "creativity": sum(s["creativity"] for s in valid) / len(valid),
            "consistency": sum(s["consistency"] for s in valid) / len(valid),
        }
        all_results[model_name] = avg
        print(f"{model_name} averages: {avg}\n")

    with open(f"{EVAL_DIR}/llm_judge_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Summary saved.")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
