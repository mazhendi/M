"""Offline frozen English CLIP token cache. No images or masks are read."""
import argparse
import hashlib
from pathlib import Path
import torch
from utils.text_polyp_data import read_texts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--clip_path', required=True, help='Local openai/clip-vit-base-patch32 snapshot')
    p.add_argument('--output', required=True)
    p.add_argument('--disable_csv', help='Reviewed, fixed disable list with split,dataset,filename')
    p.add_argument('--batchsize', type=int, default=32)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if args.batchsize < 1:
        p.error('--batchsize must be positive')
    from transformers import CLIPTokenizerFast, CLIPTextModel
    tokenizer = CLIPTokenizerFast.from_pretrained(args.clip_path, local_files_only=True)
    encoder = CLIPTextModel.from_pretrained(args.clip_path, local_files_only=True).to(args.device).eval()
    encoder.requires_grad_(False)
    records = read_texts(args.csv)
    disabled = set()
    if args.disable_csv:
        import csv
        with open(args.disable_csv, encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                disabled.add(tuple(row[k].strip() for k in ('split', 'dataset', 'filename')))
        if disabled - records.keys():
            raise ValueError('Disable CSV contains unknown keys')
    length = encoder.config.max_position_embeddings
    dim = encoder.config.hidden_size
    result, truncated = {}, 0
    keys = list(records)
    for start in range(0, len(keys), args.batchsize):
        batch = keys[start:start + args.batchsize]
        texts = ['' if k in disabled else records[k] for k in batch]
        raw = tokenizer(texts, truncation=False)['input_ids']
        truncated += sum(len(ids) > length for ids in raw)
        inputs = tokenizer(texts, padding='max_length', truncation=True,
                           max_length=length, return_tensors='pt')
        # Exclude BOS/EOS/padding: B receives actual word-piece tokens only.
        valid = inputs['attention_mask'].bool()
        valid &= inputs['input_ids'] != tokenizer.bos_token_id
        valid &= inputs['input_ids'] != tokenizer.eos_token_id
        for i, text in enumerate(texts):
            if not text.strip():
                valid[i] = False
        with torch.inference_mode():
            tokens = encoder(**{k: v.to(args.device) for k, v in inputs.items()}).last_hidden_state.cpu()
        tokens = tokens.masked_fill(~valid[..., None], 0).half()
        for i, key in enumerate(batch):
            result[key] = {'tokens': tokens[i].clone(), 'token_valid': valid[i].clone()}
        print(f'Cached {min(start + len(batch), len(keys))}/{len(keys)}', flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sha = lambda x: hashlib.sha256(Path(x).read_bytes()).hexdigest()
    torch.save({'format_version': 1, 'records': result, 'text_dim': dim,
                'max_length': length, 'clip_path': str(Path(args.clip_path).resolve()),
                'csv_sha256': sha(args.csv), 'disable_sha256': sha(args.disable_csv) if args.disable_csv else None,
                'truncated_rows': truncated, 'token_policy': 'last_hidden_state; exclude BOS/EOS/pad'}, output)
    print(f'Saved {output}; truncated={truncated}; empty/disabled={sum(not r["token_valid"].any() for r in result.values())}')


if __name__ == '__main__':
    main()
