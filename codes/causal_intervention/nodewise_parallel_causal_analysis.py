"""
causal_analysis.py
==================
Intervention-Based Causal Analysis for HPC Failure Events (SC2026)

Causal discovery via Pearl's do-calculus on a trained
SequentialFailureTransformer.

Vocabulary layout (from common.py):
    Indices 0–86  : 87 real failure event types
    Index   87    : <PAD>
    Index   88    : <UNK>
    Index   89    : <MASK>
    Total         : 90  (= model vocab_size)

Key design decisions for paper rigor:
  1. Special tokens (<PAD>, <UNK>, <MASK>) are EXCLUDED from all ATE pairs
  2. Bootstrap 95% CI on every accepted causal edge
  3. Temporal ordering filter (cause must precede effect on average)
  4. Multi-level cascade discovery via BFS (up to max_depth hops)
  5. Output structured for triangulation consensus with PCMCI / Transfer Entropy
  6. Node boundary-aware temporal gap calculation for node-wise sorted data
"""

import json
import logging
import pickle
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from tqdm import tqdm

log = logging.getLogger(__name__)

# Special tokens that must never appear as cause or effect
SPECIAL_TOKEN_NAMES = {"<PAD>", "<UNK>", "<MASK>"}


# ---------------------------------------------------------------------------
# Core Analyzer
# ---------------------------------------------------------------------------

class InterventionCausalAnalyzer:
    """
    Causal discovery using model-based interventions (Pearl's do-calculus).

    For every (cause, effect) pair among the 87 real event types:
        ATE(cause → effect) = E[P(effect | history)]
                            - E[P(effect | history with cause masked)]

    An edge is accepted only when ALL THREE gates pass:
        (a) ATE  > significance_threshold
        (b) bootstrap 95% CI lower-bound > 0  (CI excludes zero)
        (c) cause precedes effect on average   (temporal ordering)

    Matrices are populated externally by run_causal_analysis.py after the
    multi-node parallel merge — do not call build_ate_matrix() directly.
    """

    def __init__(self, model, label_mapping, idx_to_label, device="cuda"):
        """
        Args:
            model         : Trained SequentialFailureTransformer (eval mode)
            label_mapping : dict  event_name (str) -> int index
                            Must include '<PAD>', '<UNK>', '<MASK>'
            idx_to_label  : dict  int index -> event_name (str)
            device        : 'cuda' | 'cuda:N' | 'cpu'
        """
        self.model         = model.to(device)
        self.model.eval()
        self.label_mapping = label_mapping
        self.idx_to_label  = idx_to_label
        self.device        = device
        self.n_vocab       = len(label_mapping)   # 90 (includes special tokens)

        # Special token indices — resolved from label_mapping
        self.pad_idx  = label_mapping.get("<PAD>",  87)
        self.unk_idx  = label_mapping.get("<UNK>",  88)
        self.mask_idx = label_mapping.get("<MASK>", 89)

        # Real event indices: everything except special tokens (0–86)
        self._special_indices = {self.pad_idx, self.unk_idx, self.mask_idx}
        self._real_event_indices = sorted(
            idx for name, idx in label_mapping.items()
            if name not in SPECIAL_TOKEN_NAMES
        )
        log.info(f"Vocabulary: {self.n_vocab} total tokens, "
                 f"{len(self._real_event_indices)} real events "
                 f"(excluding {sorted(self._special_indices)} special tokens)")

        # Results — populated externally after multi-node merge
        self.ate_matrix      = None   # (n_real, n_real) float32
        self.ci_low_matrix   = None
        self.ci_high_matrix  = None
        self.temporal_matrix = None   # (n_real, n_real) bool
        self.accepted_edges  = []
        self.causal_graph    = nx.DiGraph()
        # _event_indices: the ordered list used when building the matrices
        # defaults to all real events; overridden by run_causal_analysis.py
        self._event_indices  = self._real_event_indices[:]

    # ------------------------------------------------------------------
    # ATE computation  (called per-rank during parallel analysis)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _batch_probabilities(self, event_ids, time_deltas):
        """
        Forward pass → softmax at the last non-PAD position.
        Returns: (B, vocab_size) float32 on CPU.
        """
        logits   = self.model(event_ids, time_deltas)          # (B, T, V)
        lengths  = (event_ids != self.pad_idx).sum(dim=1)      # (B,)
        last_idx = (lengths - 1).clamp(min=0)                  # (B,)
        last_logits = logits[
            torch.arange(logits.size(0), device=logits.device),
            last_idx
        ]                                                       # (B, V)
        return last_logits.softmax(dim=-1).cpu().float()

    @torch.no_grad()
    def compute_ate(self, dataloader, cause_idx, effect_idx,
                    n_bootstrap=500, min_occurrences=10):
        """
        Compute Average Treatment Effect: do(cause) → effect.

        Intervention: replace every occurrence of cause_idx in the sequence
        with <MASK> (index 89), then measure the change in P(effect).

        Args:
            dataloader      : DataLoader over the analysis split
            cause_idx       : int, must NOT be a special token
            effect_idx      : int, must NOT be a special token
            n_bootstrap     : bootstrap iterations for 95% CI
            min_occurrences : minimum number of sequences containing cause_idx;
                              returns (0,0,0,0) if fewer sequences found

        Returns:
            ate           : float  ATE point estimate (positive = causal)
            ci_lo         : float  bootstrap 2.5th percentile
            ci_hi         : float  bootstrap 97.5th percentile
            mean_time_gap : float  mean(pos_effect) - mean(pos_cause) per seq;
                            positive = cause precedes effect
        """
        assert cause_idx  not in self._special_indices, \
            f"cause_idx {cause_idx} is a special token — invalid"
        assert effect_idx not in self._special_indices, \
            f"effect_idx {effect_idx} is a special token — invalid"

        p_natural_list    = []
        p_intervened_list = []
        time_gaps         = []

        for batch in dataloader:
            event_ids   = batch['event_ids'].to(self.device)    # (B, T)
            time_deltas = batch['time_deltas'].to(self.device)  # (B, T)

            # Keep only sequences that contain cause_idx
            has_cause = (event_ids == cause_idx).any(dim=1)     # (B,)
            if has_cause.sum() == 0:
                continue

            event_ids   = event_ids[has_cause]
            time_deltas = time_deltas[has_cause]

            # Natural: P(effect | history)
            p_nat = self._batch_probabilities(event_ids, time_deltas)
            p_natural_list.append(p_nat[:, effect_idx].numpy())

            # Intervened: P(effect | history with cause masked)
            event_ids_int = event_ids.clone()
            event_ids_int[event_ids_int == cause_idx] = self.mask_idx
            p_int = self._batch_probabilities(event_ids_int, time_deltas)
            p_intervened_list.append(p_int[:, effect_idx].numpy())

            # Temporal gap: does cause appear before effect on average?
            # Node-boundary aware: skip sequences where cause and effect
            # span a node boundary (time delta clipped to 0 indicates boundary)
            for seq, deltas in zip(event_ids.cpu(), time_deltas.cpu()):
                c_pos = (seq == cause_idx).nonzero(as_tuple=True)[0]
                e_pos = (seq == effect_idx).nonzero(as_tuple=True)[0]
                if len(c_pos) == 0 or len(e_pos) == 0:
                    continue

                # Detect node boundaries — clipped delta of 0 at non-start
                # position indicates a node transition
                boundary_positions = (deltas[1:] == 0).nonzero(as_tuple=True)[0] + 1

                c_mean = c_pos.float().mean().item()
                e_mean = e_pos.float().mean().item()

                if len(boundary_positions) > 0:
                    # Check all boundaries — cause and effect must be in
                    # the same node segment for temporal ordering to be valid
                    in_same_segment = True
                    for bp in boundary_positions:
                        bp = bp.item()
                        if (c_mean < bp) != (e_mean < bp):
                            in_same_segment = False
                            break
                    if in_same_segment:
                        time_gaps.append(e_mean - c_mean)
                    # else: cross-boundary — skip this sequence
                else:
                    # No boundary — purely within one node, safe to use
                    time_gaps.append(e_mean - c_mean)

        if not p_natural_list:
            return 0.0, 0.0, 0.0, 0.0

        p_nat_all = np.concatenate(p_natural_list)
        p_int_all = np.concatenate(p_intervened_list)

        if len(p_nat_all) < min_occurrences:
            return 0.0, 0.0, 0.0, 0.0

        # Point estimate
        ate = float(np.mean(p_nat_all) - np.mean(p_int_all))

        # Bootstrap CI (vectorised for speed)
        diffs = p_nat_all - p_int_all
        n     = len(diffs)
        rng   = np.random.default_rng()
        boot_idx   = rng.integers(0, n, size=(n_bootstrap, n))
        boot_means = diffs[boot_idx].mean(axis=1)
        ci_lo = float(np.percentile(boot_means, 2.5))
        ci_hi = float(np.percentile(boot_means, 97.5))

        mean_time_gap = float(np.mean(time_gaps)) if time_gaps else 0.0

        return ate, ci_lo, ci_hi, mean_time_gap

    # ------------------------------------------------------------------
    # Event index helpers
    # ------------------------------------------------------------------

    def get_analysis_event_indices(self, top_k=None, dataloader=None):
        """
        Return ordered list of event indices to analyse.

        If top_k is None (or >= number of real events): returns all 87 real
        event indices (0–86), excluding special tokens.

        If top_k < 87: returns the top_k most frequent real events measured
        from dataloader (special tokens automatically excluded).

        This is the SINGLE authoritative source of event_indices —
        called once by rank 0 and broadcast via event_indices.json.
        """
        n_real = len(self._real_event_indices)

        if top_k is None or top_k >= n_real:
            log.info(f"Using all {n_real} real event indices (no special tokens)")
            return self._real_event_indices[:]

        assert dataloader is not None, \
            "dataloader required when top_k < total real events"

        counts = np.zeros(self.n_vocab, dtype=np.int64)
        for batch in dataloader:
            ids = batch['event_ids'].numpy().flatten()
            np.add.at(counts, ids[(ids >= 0) & (ids < self.n_vocab)], 1)

        # Zero out special tokens so they cannot be selected
        for idx in self._special_indices:
            counts[idx] = 0

        top_k_indices = np.argsort(counts)[::-1][:top_k].tolist()
        log.info(f"Top-{top_k} most frequent real events selected "
                 f"(special tokens excluded)")
        return top_k_indices

    # kept for backward compatibility — delegates to get_analysis_event_indices
    def _get_top_k_events(self, dataloader, k):
        return self.get_analysis_event_indices(top_k=k, dataloader=dataloader)

    # ------------------------------------------------------------------
    # Edge extraction  (rank 0, after merge)
    # ------------------------------------------------------------------

    def extract_edges(self, significance_threshold=0.02,
                      require_temporal_order=True):
        """
        Accept causal edges passing all three gates:
            1. ATE  > significance_threshold
            2. Bootstrap CI lower-bound > 0   (CI excludes zero)
            3. cause precedes effect on average (if require_temporal_order)

        Populates self.accepted_edges and self.causal_graph.
        Returns list of edge dicts sorted by ATE descending.
        """
        assert self.ate_matrix is not None, \
            "ate_matrix is None — run merge_partial_matrices() first"

        n     = len(self._event_indices)
        edges = []

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue

                ate   = float(self.ate_matrix[i, j])
                ci_lo = float(self.ci_low_matrix[i, j])
                ci_hi = float(self.ci_high_matrix[i, j])
                tgap  = bool(self.temporal_matrix[i, j])

                cause_idx  = self._event_indices[i]
                effect_idx = self._event_indices[j]

                # Safety: skip if either index is a special token
                if (cause_idx  in self._special_indices or
                        effect_idx in self._special_indices):
                    continue

                if ate   <= significance_threshold:    continue  # Gate 1
                if ci_lo <= 0:                         continue  # Gate 2
                if require_temporal_order and not tgap: continue  # Gate 3

                edges.append({
                    'cause':      self.idx_to_label.get(cause_idx,  str(cause_idx)),
                    'effect':     self.idx_to_label.get(effect_idx, str(effect_idx)),
                    'cause_idx':  cause_idx,
                    'effect_idx': effect_idx,
                    'ate':        ate,
                    'ci_lo':      ci_lo,
                    'ci_hi':      ci_hi,
                })

        edges.sort(key=lambda x: x['ate'], reverse=True)
        self.accepted_edges = edges

        # Build NetworkX directed graph
        self.causal_graph = nx.DiGraph()
        for e in edges:
            self.causal_graph.add_edge(
                e['cause'], e['effect'],
                weight=e['ate'],
                ci_lo=e['ci_lo'],
                ci_hi=e['ci_hi']
            )

        log.info(f"Accepted {len(edges)} causal edges "
                 f"({self.causal_graph.number_of_nodes()} nodes)")
        return edges

    # ------------------------------------------------------------------
    # Cascade discovery  (BFS, rank 0 only)
    # ------------------------------------------------------------------

    def discover_cascades(self, root_events=None, max_depth=5,
                          min_path_ate=0.02):
        """
        BFS from root events to discover multi-hop failure cascades.

        Args:
            root_events  : list of event name strings to seed from.
                           Defaults to graph nodes with in-degree = 0.
            max_depth    : maximum cascade length (hops)
            min_path_ate : prune any path whose weakest edge < this

        Returns:
            list of dicts: {root, path, depth, min_ate, product_ate, path_str}
            sorted by (-depth, -min_ate)
        """
        if not self.accepted_edges:
            log.warning("No edges accepted — causal graph is empty. "
                        "Check ATE matrix for missing rows.")
            return []

        G = self.causal_graph

        if root_events is None:
            root_events = [n for n in G.nodes() if G.in_degree(n) == 0]
            if not root_events:
                # fallback: top-5 by total outgoing ATE weight
                root_events = sorted(
                    G.nodes(),
                    key=lambda n: sum(
                        d['weight'] for _, _, d in G.out_edges(n, data=True)
                    ),
                    reverse=True
                )[:5]

        cascades = []

        for root in root_events:
            if root not in G:
                continue

            queue         = [(root, [root], 1.0)]
            visited_paths = set()

            while queue:
                node, path, min_ate = queue.pop(0)
                if len(path) > max_depth + 1:
                    continue

                for _, neighbor, edata in G.out_edges(node, data=True):
                    if neighbor in path:
                        continue
                    edge_ate = edata['weight']
                    new_min  = min(min_ate, edge_ate)
                    if new_min < min_path_ate:
                        continue

                    new_path = path + [neighbor]
                    path_key = tuple(new_path)
                    if path_key in visited_paths:
                        continue
                    visited_paths.add(path_key)

                    product_ate = float(np.prod([
                        G[new_path[k]][new_path[k + 1]]['weight']
                        for k in range(len(new_path) - 1)
                    ]))

                    if len(new_path) >= 2:
                        cascades.append({
                            'root':        root,
                            'path':        new_path,
                            'depth':       len(new_path) - 1,
                            'min_ate':     float(new_min),
                            'product_ate': product_ate,
                            'path_str':    ' → '.join(new_path),
                        })

                    queue.append((neighbor, new_path, new_min))

        cascades.sort(key=lambda x: (-x['depth'], -x['min_ate']))
        log.info(f"Found {len(cascades)} cascade paths "
                 f"(max depth "
                 f"{max((c['depth'] for c in cascades), default=0)})")
        return cascades

    # ------------------------------------------------------------------
    # Triangulation export
    # ------------------------------------------------------------------

    def export_for_triangulation(self, output_path):
        """
        Export edges as CSV for the triangulation consensus module.
        Schema: cause, effect, weight (ATE), ci_lo, ci_hi, method
        """
        rows = [{
            'cause':  e['cause'],
            'effect': e['effect'],
            'weight': e['ate'],
            'ci_lo':  e['ci_lo'],
            'ci_hi':  e['ci_hi'],
            'method': 'transformer_intervention',
        } for e in self.accepted_edges]

        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)
        log.info(f"Triangulation CSV: {output_path}  ({len(df)} edges)")
        return df

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plot_ate_heatmap(self, output_path, top_n=87):
        """Full ATE heatmap over all analysed events."""
        assert self.ate_matrix is not None

        n      = min(top_n, len(self._event_indices))
        labels = [self.idx_to_label.get(i, str(i))
                  for i in self._event_indices[:n]]
        mat    = self.ate_matrix[:n, :n]

        fig, ax = plt.subplots(figsize=(max(14, n // 4), max(12, n // 4)))
        sns.heatmap(
            mat, xticklabels=labels, yticklabels=labels,
            cmap='RdYlGn', center=0, ax=ax,
            cbar_kws={'label': 'ATE (causal effect strength)'}
        )
        ax.set_title(
            f'Intervention-Based Causal Effect Matrix — Frontier HPC\n'
            f'(row = cause event, col = effect event)  n={n}',
            fontsize=12
        )
        ax.set_xlabel('Effect Event')
        ax.set_ylabel('Cause Event')
        plt.xticks(rotation=45, ha='right', fontsize=max(4, 7 - n // 30))
        plt.yticks(rotation=0,             fontsize=max(4, 7 - n // 30))
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        log.info(f"ATE heatmap: {output_path}")

    def plot_causal_graph(self, output_path, top_n_edges=40):
        """Directed causal graph — top edges by ATE, edge width ∝ ATE."""
        G = self.causal_graph
        if G.number_of_edges() == 0:
            log.warning("No edges to plot — causal graph is empty.")
            return

        top_edges = sorted(
            G.edges(data=True), key=lambda x: x[2]['weight'], reverse=True
        )[:top_n_edges]

        sub_G = nx.DiGraph()
        for u, v, d in top_edges:
            sub_G.add_edge(u, v, **d)

        fig, ax = plt.subplots(figsize=(18, 14))
        pos = nx.spring_layout(sub_G, seed=42, k=3.0)

        node_sizes   = [300 + 300 * sub_G.out_degree(n) for n in sub_G.nodes()]
        edge_weights = [d['weight'] * 15 for _, _, d in sub_G.edges(data=True)]

        # Colour nodes by category prefix
        category_colours = {
            'HW_': '#e74c3c', 'GPU_': '#8e44ad', 'NET_': '#2980b9',
            'FS_': '#27ae60',  'STO_': '#16a085', 'SYS_': '#f39c12',
            'CTX_': '#d35400', 'SVC_': '#7f8c8d', 'APP_': '#2c3e50',
            'SEC_': '#c0392b', 'INFO_': '#95a5a6',
        }
        node_colours = []
        for n in sub_G.nodes():
            colour = '#bdc3c7'
            for prefix, c in category_colours.items():
                if n.startswith(prefix):
                    colour = c
                    break
            node_colours.append(colour)

        nx.draw_networkx_nodes(sub_G, pos, node_size=node_sizes,
                               node_color=node_colours, alpha=0.9, ax=ax)
        nx.draw_networkx_labels(sub_G, pos, font_size=6, ax=ax,
                                font_color='white', font_weight='bold')
        nx.draw_networkx_edges(sub_G, pos, width=edge_weights,
                               edge_color='#2c3e50', alpha=0.55,
                               arrows=True, arrowsize=18,
                               connectionstyle='arc3,rad=0.12', ax=ax)

        # Legend
        legend_handles = [
            plt.Line2D([0], [0], marker='o', color='w',
                       markerfacecolor=c, markersize=9, label=pfx.rstrip('_'))
            for pfx, c in category_colours.items()
        ]
        ax.legend(handles=legend_handles, loc='lower left',
                  fontsize=7, title='Category', title_fontsize=8)

        ax.set_title(
            f'Top-{top_n_edges} Causal Edges — Frontier HPC Failure Events\n'
            f'Edge width ∝ ATE  |  Node colour = event category',
            fontsize=12
        )
        ax.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        log.info(f"Causal graph: {output_path}")

    def plot_category_summary(self, output_path):
        """
        Bar chart: total outgoing ATE weight per event category.
        Useful for the paper — shows which subsystem causes the most cascades.
        """
        if not self.accepted_edges:
            log.warning("No edges — skipping category summary plot.")
            return

        category_prefixes = [
            'HW_', 'GPU_', 'NET_', 'FS_', 'STO_', 'SYS_',
            'CTX_', 'SVC_', 'APP_', 'SEC_', 'INFO_'
        ]

        cat_ate = defaultdict(float)
        for e in self.accepted_edges:
            for pfx in category_prefixes:
                if e['cause'].startswith(pfx):
                    cat_ate[pfx.rstrip('_')] += e['ate']
                    break
            else:
                cat_ate['OTHER'] += e['ate']

        cats   = sorted(cat_ate, key=cat_ate.get, reverse=True)
        values = [cat_ate[c] for c in cats]

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(cats, values, color='steelblue', edgecolor='white')
        ax.bar_label(bars, fmt='%.3f', fontsize=8)
        ax.set_xlabel('Event Category')
        ax.set_ylabel('Total Outgoing ATE Weight')
        ax.set_title('Causal Impact by Event Category — Frontier HPC\n'
                     '(sum of ATE for all accepted outgoing edges)')
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        log.info(f"Category summary: {output_path}")

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def print_top_edges(self, n=30):
        print(f"\n{'='*85}")
        print(f"TOP {n} CAUSAL EDGES  (Transformer Intervention, SC2026)")
        print(f"{'='*85}")
        print(f"{'Rank':<5} {'Cause':<22} {'Effect':<22} "
              f"{'ATE':>8} {'CI_lo':>8} {'CI_hi':>8}")
        print('-' * 85)
        for i, e in enumerate(self.accepted_edges[:n], 1):
            print(f"{i:<5} {e['cause'][:21]:<22} {e['effect'][:21]:<22} "
                  f"{e['ate']:>8.4f} {e['ci_lo']:>8.4f} {e['ci_hi']:>8.4f}")

    def print_top_cascades(self, cascades, n=20):
        print(f"\n{'='*85}")
        print(f"TOP {n} MULTI-HOP FAILURE CASCADES")
        print(f"{'='*85}")
        for i, c in enumerate(cascades[:n], 1):
            print(f"\n[{i}] depth={c['depth']}  "
                  f"min_ATE={c['min_ate']:.4f}  "
                  f"product_ATE={c['product_ate']:.6f}")
            print(f"    {c['path_str']}")

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, output_dir):
        """Save all analysis outputs to output_dir."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Edges CSV
        pd.DataFrame(self.accepted_edges).to_csv(
            output_dir / 'causal_edges.csv', index=False
        )

        # Causal graph — GEXF (portable XML; write_gpickle removed in NX 3.x)
        nx.write_gexf(self.causal_graph, output_dir / 'causal_graph.gexf')

        # Matrices
        if self.ate_matrix is not None:
            np.save(output_dir / 'ate_matrix.npy',     self.ate_matrix)
            np.save(output_dir / 'ci_low_matrix.npy',  self.ci_low_matrix)
            np.save(output_dir / 'ci_high_matrix.npy', self.ci_high_matrix)

        # Metadata
        meta = {
            'n_real_events':   len(self._real_event_indices),
            'n_vocab':         self.n_vocab,
            'special_indices': sorted(self._special_indices),
            'event_indices':   self._event_indices,
            'n_edges':         len(self.accepted_edges),
            'n_nodes':         self.causal_graph.number_of_nodes(),
        }
        with open(output_dir / 'metadata.json', 'w') as f:
            json.dump(meta, f, indent=2)

        log.info(f"Saved causal analysis outputs to {output_dir}")