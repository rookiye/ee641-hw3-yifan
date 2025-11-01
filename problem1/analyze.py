"""
Analysis and visualization of attention patterns.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import argparse
from tqdm import tqdm

from model import Seq2SeqTransformer
from dataset import create_dataloaders, get_vocab_size
from attention import create_causal_mask


def extract_attention_weights(model, dataloader, device, num_samples=100):
    """
    Extract attention weights from model for analysis.
    """
    model.eval()

    all_encoder_attentions = []
    all_decoder_self_attentions = []
    all_decoder_cross_attentions = []
    all_inputs = []
    all_targets = []

    samples_collected = 0

    with torch.no_grad():
        for batch in dataloader:
            if samples_collected >= num_samples:
                break

            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            batch_size = inputs.size(0)

            # Collect per-pass attention
            encoder_attentions = []
            decoder_self_attentions = []
            decoder_cross_attentions = []

            def make_hook(attn_list):
                def hook(module, inp, out):
                    attn_list.append(out[1].detach().cpu())
                return hook

            # Register hooks
            enc_hooks = [layer.self_attn.register_forward_hook(make_hook(encoder_attentions))
                         for layer in model.encoder_layers]
            dec_self_hooks = [layer.self_attn.register_forward_hook(make_hook(decoder_self_attentions))
                              for layer in model.decoder_layers]
            dec_cross_hooks = [layer.cross_attn.register_forward_hook(make_hook(decoder_cross_attentions))
                               for layer in model.decoder_layers]

            # Forward pass (teacher forcing-style to expose attention at each time step)
            decoder_input = targets[:, :-1]
            tgt_mask = create_causal_mask(decoder_input.size(1), device=device)
            _ = model(inputs, decoder_input, tgt_mask=tgt_mask)

            # Unregister hooks
            for h in enc_hooks + dec_self_hooks + dec_cross_hooks:
                h.remove()

            # Collect samples (truncate to requested count)
            take = min(batch_size, num_samples - samples_collected)
            all_inputs.extend(inputs[:take].cpu().numpy())
            all_targets.extend(targets[:take].cpu().numpy())

            # Each list contains tensors per-layer: [L tensors of shape B x H x Lq x Lk]
            # Stack layers, then slice first `take` examples.
            if encoder_attentions:
                enc_stack = [t[:take] for t in encoder_attentions]
                all_encoder_attentions.append(enc_stack)
            if decoder_self_attentions:
                decs_stack = [t[:take] for t in decoder_self_attentions]
                all_decoder_self_attentions.append(decs_stack)
            if decoder_cross_attentions:
                decc_stack = [t[:take] for t in decoder_cross_attentions]
                all_decoder_cross_attentions.append(decc_stack)

            samples_collected += take

    return {
        'encoder_attention': all_encoder_attentions,
        'decoder_self_attention': all_decoder_self_attentions,
        'decoder_cross_attention': all_decoder_cross_attentions,
        'inputs': all_inputs,
        'targets': all_targets
    }


def visualize_attention_pattern(attention_weights, input_tokens, output_tokens,
                               title="Attention Pattern", save_path=None):
    """Visualize attention weights as heatmap."""
    num_heads = attention_weights.shape[0]

    fig, axes = plt.subplots(2, (num_heads + 1) // 2,
                             figsize=(5 * ((num_heads + 1) // 2), 8))
    axes = axes.flatten()

    for head_idx in range(num_heads):
        ax = axes[head_idx]
        sns.heatmap(attention_weights[head_idx], ax=ax, cmap='Blues', cbar=True,
                    square=True, xticklabels=input_tokens, yticklabels=output_tokens,
                    vmin=0, vmax=1)
        ax.set_title(f'Head {head_idx + 1}')
        ax.set_xlabel('Input Position')
        ax.set_ylabel('Output Position')

    for idx in range(num_heads, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def _entropy(p, eps=1e-9):
    p = np.clip(p, eps, 1.0)
    return float(-(p * np.log(p)).sum())


def analyze_head_specialization(attention_data, output_dir):
    """
    Compute simple per-head statistics and save to JSON.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    head_stats = {"encoder": [], "decoder_self": [], "decoder_cross": []}

    def analyze_stack(stacks, tag):
        # stacks: list over batches; each item is list over layers; each tensor shape [B, H, Lq, Lk]
        if not stacks:
            return
        # Concatenate over batches for each layer
        layers = list(zip(*stacks))  # list of length num_layers; each is list of tensors per batch
        for layer_idx, batch_tensors in enumerate(layers):
            attn = torch.cat(batch_tensors, dim=0).numpy()  # [N, H, Lq, Lk]
            N, H, Lq, Lk = attn.shape
            layer_stat = []
            for h in range(H):
                A = attn[:, h]  # [N, Lq, Lk]
                # Operator token assumed id=10 appears once in input; approximate: '+' at column 3 for 3+3 digits
                op_col = 3 if Lk > 3 else Lk - 1
                avg_to_plus = float(A[:, :, op_col].mean())
                # Diagonal attention (min(Lq,Lk))
                diag_len = min(Lq, Lk)
                diag_vals = A[:, np.arange(diag_len), np.arange(diag_len)]
                avg_diag = float(diag_vals.mean())
                # Entropy (average over all queries)
                avg_entropy = float(np.mean([_entropy(row) for row in A.reshape(-1, Lk)]))
                layer_stat.append({
                    "layer": layer_idx,
                    "head": h,
                    "avg_to_plus": avg_to_plus,
                    "avg_diag": avg_diag,
                    "avg_entropy": avg_entropy
                })
            head_stats[tag].extend(layer_stat)

    analyze_stack(attention_data.get('encoder_attention', []), 'encoder')
    analyze_stack(attention_data.get('decoder_self_attention', []), 'decoder_self')
    analyze_stack(attention_data.get('decoder_cross_attention', []), 'decoder_cross')

    with open(output_dir / 'head_analysis.json', 'w') as f:
        json.dump(head_stats, f, indent=2)
    return head_stats


def _with_head_zeroed(module, head_idx):
    """Temporarily zero one head by patching combine_heads inside a context."""
    orig = module.combine_heads
    def combine_heads_patched(x):
        x = x.clone()
        x[:, head_idx] = 0
        return orig(x)
    return orig, combine_heads_patched


def ablation_study(model, dataloader, device, output_dir):
    """Perform per-head ablation by zeroing one head before combine."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Running head ablation study...")
    baseline_acc = evaluate_model(model, dataloader, device)
    print(f"Baseline accuracy: {baseline_acc:.2%}")

    ablation_results = {'baseline': baseline_acc, 'heads': {}}

    # Iterate all attention modules
    modules = []
    for i, layer in enumerate(model.encoder_layers):
        modules.append((f'enc_self_L{i}', layer.self_attn))
    for i, layer in enumerate(model.decoder_layers):
        modules.append((f'dec_self_L{i}', layer.self_attn))
        modules.append((f'dec_cross_L{i}', layer.cross_attn))

    for name, mod in modules:
        H = mod.num_heads
        for h in range(H):
            # Patch combine_heads to zero head h
            orig, patched = _with_head_zeroed(mod, h)
            mod.combine_heads = patched
            acc = evaluate_model(model, dataloader, device)
            mod.combine_heads = orig
            ablation_results['heads'][f'{name}_H{h}'] = acc

    with open(output_dir / 'ablation_results.json', 'w') as f:
        json.dump(ablation_results, f, indent=2)

    plot_head_importance(ablation_results, output_dir / 'head_importance.png')
    return ablation_results


def evaluate_model(model, dataloader, device):
    """Evaluate whole-sequence accuracy using greedy decoding."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            preds = model.generate(inputs, max_len=targets.size(1))
            # Compare as exact string match (ignore pad=0 by trimming right zeros for both)
            for i in range(inputs.size(0)):
                tgt = targets[i].tolist()
                pred = preds[i].tolist()
                # right-trim zeros
                while tgt and tgt[-1] == 0:
                    tgt.pop()
                while pred and pred[-1] == 0:
                    pred.pop()
                correct += int(tgt == pred)
                total += 1
    return correct / max(total, 1)


def plot_head_importance(ablation_results, save_path):
    """Bar plot of accuracy drop per (layer, head)."""
    baseline = ablation_results['baseline']
    items = sorted([(k, baseline - v) for k, v in ablation_results['heads'].items()],
                   key=lambda x: x[1], reverse=True)
    labels = [k for k, _ in items]
    drops = [v for _, v in items]

    plt.figure(figsize=(max(12, len(labels) * 0.6), 6))
    plt.bar(range(len(labels)), drops)
    plt.xticks(range(len(labels)), labels, rotation=60, ha='right')
    plt.ylabel('Accuracy drop')
    plt.title('Head importance (accuracy drop when ablated)')
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def _tokens_to_readable(arr):
    # Map token ids to characters; 10 is '+'
    return [str(t) if t != 10 else '+' for t in arr]


def visualize_example_predictions(model, dataloader, device, output_dir, num_examples=5):
    """Print a few examples and save attention heatmaps."""
    output_dir = Path(output_dir)
    ex_dir = output_dir / 'attention_patterns' / 'examples'
    ex_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    shown = 0
    with torch.no_grad():
        for batch in dataloader:
            if shown >= num_examples:
                break
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            input_seq = inputs[0:1]
            target_seq = targets[0]

            pred = model.generate(input_seq, max_len=target_seq.size(0))

            input_str = ' '.join(_tokens_to_readable(input_seq[0].cpu().tolist()))
            target_str = ''.join(_tokens_to_readable(target_seq.cpu().tolist()))
            pred_str = ''.join(_tokens_to_readable(pred[0].cpu().tolist()))

            print(f"\nExample {shown + 1}:")
            print(f"  Input:  {input_str}")
            print(f"  Target: {target_str}")
            print(f"  Pred:   {pred_str}")
            print(f"  Correct: {target_str == pred_str}")

            # Capture decoder self-attention (last layer) for this example
            attn_list = []
            hook = model.decoder_layers[-1].self_attn.register_forward_hook(
                lambda m, i, o: attn_list.append(o[1].detach().cpu())
            )
            dec_in = target_seq.unsqueeze(0)[:, :-1]
            tgt_mask = create_causal_mask(dec_in.size(1), device=device)
            _ = model(input_seq, dec_in, tgt_mask=tgt_mask)
            hook.remove()
            if attn_list:
                attn = attn_list[-1][0]  # [H, Lq, Lk] for this sample
                in_tokens = _tokens_to_readable(input_seq[0].cpu().tolist())
                out_tokens = _tokens_to_readable(dec_in[0].cpu().tolist())
                save_path = ex_dir / f'example_{shown}.png'
                visualize_attention_pattern(attn.numpy(), in_tokens, out_tokens,
                                            title='Decoder self-attention (last layer)',
                                            save_path=save_path)
            shown += 1


def main():
    parser = argparse.ArgumentParser(description='Analyze attention patterns')
    parser.add_argument('--model-path', required=True, help='Path to trained model')
    parser.add_argument('--data-dir', default='data', help='Data directory')
    parser.add_argument('--output-dir', default='results', help='Output directory')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--num-samples', type=int, default=100, help='Number of samples to analyze')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')

    args = parser.parse_args()

    # Load model
    vocab_size = get_vocab_size()
    model = Seq2SeqTransformer(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=512
    ).to(args.device)

    model.load_state_dict(torch.load(args.model_path))
    print(f"Loaded model from {args.model_path}")

    # Load data
    _, _, test_loader = create_dataloaders(args.data_dir, args.batch_size)

    # Create output directories
    output_dir = Path(args.output_dir)
    (output_dir / 'attention_patterns').mkdir(parents=True, exist_ok=True)
    (output_dir / 'head_analysis').mkdir(parents=True, exist_ok=True)

    # Extract attention weights
    print("Extracting attention weights...")
    attention_data = extract_attention_weights(
        model, test_loader, args.device, args.num_samples
    )

    # Analyze head specialization
    _ = analyze_head_specialization(
        attention_data, output_dir / 'head_analysis'
    )

    # Run ablation study
    _ = ablation_study(
        model, test_loader, args.device, output_dir / 'head_analysis'
    )

    # Visualize example predictions
    visualize_example_predictions(
        model, test_loader, args.device, output_dir, num_examples=5
    )

    print(f"\nAnalysis complete! Results saved to {output_dir}")


if __name__ == '__main__':
    main()
