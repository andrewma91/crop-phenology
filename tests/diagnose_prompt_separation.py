import sys

import open_clip
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from data.align_labels import STAGE_POSITIONS
from models.clip_pseudolabels import build_default_prompts

MODEL_NAME = "hf-hub:imageomics/bioclip-2"

def main():
    prompts_dict = build_default_prompts(STAGE_POSITIONS)["corn"]
    prompts = list(prompts_dict.keys())

    print("Loading BioCLIP 2")
    model, _, _ = open_clip.create_model_and_transforms(MODEL_NAME)
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()

    with torch.no_grad():
        tokens = tokenizer(prompts)
        text_feats = F.normalize(model.encode_text(tokens), dim=-1)

    sim_matrix = (text_feats @ text_feats.T).numpy()

    print("\npairwise cos sim between stage prompts")
    print("(1.0 = same to BioCLIP's text encoder):\n")
    stage_labels = [f"stage_{i}" for i in range(len(prompts))]
    header = "".join(f"{s:>10}" for s in stage_labels)
    print(f"{'':>10}{header}")
    for i, row_name in enumerate(stage_labels):
        row = "".join(f"{sim_matrix[i, j]:>10.3f}" for j in range(len(stage_labels)))
        print(f"{row_name:>10}{row}")
    print()
    for i, (prompt_text, pos) in enumerate(prompts_dict.items()):
        print(f"stage_{i} (progress={pos:.2f}): {prompt_text}")

    off_diagonal = sim_matrix[~torch.eye(len(stage_labels), dtype=bool).numpy()]
    print(f"\nOff-diagonal mean similarity: {off_diagonal.mean():.4f} " f"(min={off_diagonal.min():.4f}, max={off_diagonal.max():.4f})")

if __name__ == "__main__":
    main()
