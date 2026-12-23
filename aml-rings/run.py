import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
SCENARIOS = ("20K_cycle200", "20K_fanin200", "20K_fanin200cycle200")
BASE = ["in_count", "out_count", "in_value", "out_value", "mean_value"]
GRAPH = ["in_degree", "out_degree", "reciprocal", "in_concentration", "out_concentration",
         "scc_size", "community_size", "community_share", "active_steps", "peak_step_share",
         "flow_balance", "distinct_neighbor_ratio"]


def read_archive(path):
    with tarfile.open(path, "r:gz") as archive:
        def read(name, **kwargs):
            with archive.extractfile(f"{path.name[:-4]}/{name}.csv") as stream:
                return pd.read_csv(stream, **kwargs)
        nodes = read("nodes")
        tx = read("transactions")
    nodes = nodes.set_index("nodeid").sort_index()
    links = tx[["sourceNodeId", "targetNodeId"]]
    if (not nodes.index.is_unique or not nodes.isFraud.isin([0, 1]).all() or not links.isin(nodes.index).all().all()
            or not np.isfinite(tx[["value", "time"]]).all().all() or (tx.value < 0).any()):
        raise ValueError(f"Invalid dataset: {path}")
    return nodes, tx


def build_graph(nodes, tx):
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes.index)
    pairs = tx.groupby(["sourceNodeId", "targetNodeId"]).value.agg(["size", "sum"])
    for (source, target), (count, value) in pairs.iterrows():
        graph.add_edge(source, target, count=int(count), value=float(value))
    components = list(nx.strongly_connected_components(graph))
    communities = nx.community.louvain_communities(graph.to_undirected(), weight=None, seed=42)
    component_sizes = {node: len(group) for group in components for node in group}
    community_ids = {node: i for i, group in enumerate(communities) for node in group}
    activity = pd.concat([
        tx[["sourceNodeId", "time"]].rename(columns={"sourceNodeId":"account"}),
        tx[["targetNodeId", "time"]].rename(columns={"targetNodeId":"account"}),
    ]).value_counts().groupby(level=0).agg(["size", "max", "sum"])
    rows = []
    for node in nodes.index:
        ins = graph.pred[node]
        outs = graph.succ[node]
        ic = sum(edge["count"] for edge in ins.values())
        oc = sum(edge["count"] for edge in outs.values())
        iv = sum(edge["value"] for edge in ins.values())
        ov = sum(edge["value"] for edge in outs.values())
        neighbors = set(ins) | set(outs)
        cid = community_ids[node]
        steps, peak, events = activity.loc[node] if node in activity.index else (0, 0, 0)
        rows.append([ic, oc, iv, ov, (iv + ov) / max(1, ic + oc),
                     len(ins), len(outs), len(set(ins) & set(outs)),
                     max((e["count"] for e in ins.values()), default=0) / max(1, ic),
                     max((e["count"] for e in outs.values()), default=0) / max(1, oc),
                     component_sizes[node], len(communities[cid]),
                     sum(community_ids[adj] == cid for adj in neighbors) / max(1, len(neighbors)),
                     steps, peak / max(1, events), min(iv, ov) / max(1e-12, iv, ov),
                     len(neighbors) / max(1, ic + oc)])
    features = pd.DataFrame(rows, index=nodes.index, columns=BASE + GRAPH)
    return graph, features, components, communities


def candidates(graph, components, communities):
    groups = {}
    def add(members, source):
        members = tuple(sorted(members))
        if 3 <= len(members) <= 20:
            groups.setdefault(members, set()).add(source)

    for kind, collection in [("scc", components), ("community", communities)]:
        for members in collection:
            add(members, kind)
    for node in graph:
        for kind, adjacent in [("fan_in", graph.pred[node]), ("fan_out", graph.succ[node])]:
            if len(adjacent) < 2:
                continue
            ordered = sorted(adjacent, key=lambda a: (-adjacent[a]["count"], -adjacent[a]["value"], a))
            for size in (3, 5, 10):
                add({node, *ordered[:size-1]}, kind)
    return groups


def models(train, test, labels):
    scores, fitted = {}, {}
    for name, cols in [("transaction_model", BASE), ("graph_model", BASE + GRAPH)]:
        estimator = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                                   l2_regularization=1, random_state=42)
        estimator.fit(train[cols], labels)
        scores[name] = pd.Series(estimator.predict_proba(test[cols])[:, 1], index=test.index)
        fitted[name] = estimator
    return scores, fitted


def evaluate_groups(graph, groups, scores, truth):
    rows = []
    for members, kinds in groups.items():
        sub = graph.subgraph(members)
        densities = nx.density(sub)
        center = max(max(dict(sub.in_degree()).values()), max(dict(sub.out_degree()).values()))
        rule = densities + center / (len(members)-1) + ("scc" in kinds)
        model_scores = {k: float(v.loc[list(members)].mean()) for k,v in scores.items()}
        rows.append({"members":members, "source":"+".join(sorted(kinds)), "size":len(members),
                     "density":densities, "rule":rule, **model_scores})
    result = pd.DataFrame(rows)
    evaluated = []
    for strategy in ["rule", *scores]:
        ranked = result.sort_values(strategy, ascending=False, kind="stable")
        for budget in (50, 100, 200):
            selected = ranked.head(budget)
            accounts = set().union(*map(set, selected.members))
            count = len(accounts & truth)
            evaluated.append({"strategy":strategy, "budget":budget, "groups":len(selected),
                              "reviewed_accounts":len(accounts), "fraud_accounts":count,
                              "member_precision":count/max(1,len(accounts)), "member_recall":count/len(truth)})
    result["known_fraud_members"] = result.members.map(lambda members: len(set(members) & truth))
    result["members"] = result.members.map(json.dumps)
    return result, pd.DataFrame(evaluated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    features, labels, counts, checksums, pairs, hashes = {}, {}, [], [], {}, {}
    for name in SCENARIOS:
        path = args.data / f"{name}.tgz"
        with path.open("rb") as stream:
            checksums.append(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {path.name}")
        nodes, tx = read_archive(path)
        graph, matrix, scc, community = build_graph(nodes, tx)
        features[name], labels[name] = matrix, nodes.isFraud
        pairs[name] = set(graph.edges)
        hashes[name] = set(pd.util.hash_pandas_object(tx, index=False))
        counts.append(dict(scenario=name, nodes=len(nodes), transactions=len(tx), edges=graph.number_of_edges(),
                           fraud_nodes=int(nodes.isFraud.sum()), first_step=tx.time.min(), last_step=tx.time.max()))
        print(f"{name}: {len(tx):,} transactions", flush=True)
    overlap = []
    for name in SCENARIOS[:2]:
        overlap.append(dict(train=name, test=SCENARIOS[-1],
                            shared_directed_pairs=len(pairs[name] & pairs[SCENARIOS[-1]]),
                            shared_exact_transactions=len(hashes[name] & hashes[SCENARIOS[-1]]),
                            shared_numeric_fraud_ids=len(set(labels[name][labels[name].eq(1)].index) &
                                                         set(nodes.index[nodes.isFraud.eq(1)]))))
    scores, fitted = models(pd.concat([features[name] for name in SCENARIOS[:2]]), matrix,
                            pd.concat([labels[name] for name in SCENARIOS[:2]]))
    out = args.output
    joblib.dump({"models":fitted, "base_features":BASE, "graph_features":BASE + GRAPH}, out/"models.joblib")
    pd.DataFrame(counts).to_csv(out/"scenarios.csv", index=False)
    pd.DataFrame(overlap).to_csv(out/"overlap.csv", index=False)
    pd.DataFrame([dict(model=name, ap=average_precision_score(nodes.isFraud, values),
                       auc=roc_auc_score(nodes.isFraud, values)) for name,values in scores.items()]).to_csv(
                           out/"account_metrics.csv", index=False)
    training_fraud_ids = set().union(*(set(labels[name][labels[name].eq(1)].index) for name in SCENARIOS[:2]))
    sensitivity_mask = ~(nodes.isFraud.eq(1) & nodes.index.isin(training_fraud_ids))
    sensitivity_labels = nodes.isFraud.loc[sensitivity_mask]
    if sensitivity_labels.nunique() == 2:
        pd.DataFrame([
            dict(model=name, n=len(sensitivity_labels), fraud_accounts=int(sensitivity_labels.sum()),
                 ap=average_precision_score(sensitivity_labels, values.loc[sensitivity_mask]),
                 auc=roc_auc_score(sensitivity_labels, values.loc[sensitivity_mask]))
            for name, values in scores.items()
        ]).to_csv(out / "known_id_sensitivity.csv", index=False)
    groups = candidates(graph, scc, community)
    truth = set(nodes.index[nodes.isFraud.eq(1)])
    covered = truth.intersection(set().union(*map(set, groups)))
    result, metrics = evaluate_groups(graph, groups, scores, truth)
    result.to_csv(out/"candidate_scores.csv.gz", index=False)
    metrics.to_csv(out/"review_metrics.csv", index=False)
    pd.DataFrame({"label":nodes.isFraud, **scores}).to_csv(out/"account_scores.csv.gz")
    (out/"data_sha256.txt").write_text("\n".join(checksums)+"\n", encoding="utf-8")
    (out/"candidate_coverage.json").write_text(json.dumps({"candidates":len(groups), "fraud_accounts_covered":len(covered),
                                                          "fraud_accounts":len(truth)}, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()


