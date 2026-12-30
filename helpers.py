import torch 
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

# I use a Mac, so I don't have CUDA 
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# ========== Linear Probe functions ===========

def _gap_capture_hook(module, inp, out, feats_list=None):
    feats_list.append(out.mean(dim=(-2, -1)).float().cpu().numpy())

# Collecting activations for Crosscoder and linear probe training

@torch.no_grad()
def collect_activations(model, loader, layers, device):

    model.eval()
    feats = {}
    labels = []
    handles = []
    for name, mod in layers.items():
    
        feats[name] = []

        def _gap_capture_hook(module, inp, out, name=name):
            pooled = out.mean(dim=(2, 3)) if out.dim() == 4 else out
            feats[name].append(pooled.float().detach().cpu().numpy())

        handles.append(mod.register_forward_hook(_gap_capture_hook)) # GAP over H,W
            

    # Collecting the activations

    for xb, yb in loader:
        xb = xb.to(device)
        model(xb)
        labels.append(yb.cpu().numpy())

    for h in handles:
        h.remove()

    # concatenate N features of size (B, C) to (N*B, C) 
    y = np.concatenate(labels)
    X = {name: np.concatenate(fs)[:len(y)] for name, fs in feats.items()}
    return X,y

# Before training a full probe, I use Cross-Validation to check if the probe has any predictive power at all 

def linear_probe(X, y, label="probe", n_splits=4):

    # Using sklearn because pytroch has no native k-fold CV
    clf = LogisticRegression(max_iter=2000, C=1.0)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=0)
    scores = cross_val_score(clf, X, y, cv=cv)
    print(f"{label}: acc = {scores.mean():.3f} +/- {scores.std():.3f}")
    return scores.mean()

# Control set for probe selectivity testing
def shuffled_control(X, y, label="shuffled", seed=0, n_splits=5):

    rng = np.random.default_rng(seed)
    return linear_probe(X, rng.permutation(y), label=label, n_splits=n_splits)


# Running the probes
def probe_checkpoint(ckpt_path, model, shape_loader, color_loader,
                      layer_dict, device):

    # Load model from checkpoint
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    # Collect activations
    shape_X, shape_y = collect_activations(model, shape_loader, layer_dict, device)
    color_X, color_y = collect_activations(model, color_loader, layer_dict, device)

    results = {}
    for name in layer_dict:
        results[name] = {
            "shape": linear_probe(shape_X[name], shape_y,
                                  label=f"{name} SHAPE"),
            "color": linear_probe(color_X[name], color_y,
                                  label=f"{name} COLOR"),
        }

    results["shuffled_color"] = shuffled_control(color_X[list(layer_dict)[-1]], color_y, label=f"{list(layer_dict)[-1]} COLOR (shuffled)")
    results["shuffled_shape"] = shuffled_control(shape_X[list(layer_dict)[-1]], shape_y, label=f"{list(layer_dict)[-1]} SHAPE (shuffled)")

    return results


# Comparing results for the same model prior to generalisation (rectange accuracy ~ 25%) vs post generalisation 
# (rectangle accuracy ~ 100%)
def compare_pre_post(pre_ckpt, post_ckpt, model, shape_loader, color_loader,
                     layer_dict, device):

    pre = probe_checkpoint(pre_ckpt, model, shape_loader, color_loader,
                           layer_dict, device)
    post = probe_checkpoint(post_ckpt, model, shape_loader, color_loader,
                            layer_dict, device)
    print("\n=== PRE vs POST transition ===")
    for name in layer_dict:
        print(f"{name}: color {pre[name]['color']:.2f} -> {post[name]['color']:.2f}"
              f" | shape {pre[name]['shape']:.2f} -> {post[name]['shape']:.2f}")
    return pre, post

# Once the cross-validation check has been completed

def fit_full_probe(X, y, label="", max_iter=1000):
    clf = LogisticRegression(max_iter=max_iter, C=1.0)
    clf.fit(X, y)
    W = clf.coef_            # (4, d)   
    acc = clf.score(X, y)    
    print(f"{label}: train acc = {acc:.3f}")
    return W, clf

def analyse_checkpoint(ckpt_path, model, shape_loader, colour_loader,
                       layer_dict, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    shape_X, shape_y = collect_activations(model, shape_loader, layer_dict, device)
    colour_X, colour_y = collect_activations(model, colour_loader, layer_dict, device)

    weights = {}
    for name in layer_dict:
        if name not in shape_X:
            continue
        W_shape, _ = fit_full_probe(shape_X[name], shape_y,
                                       label=f"{name} SHAPE")
        W_colour, _ = fit_full_probe(colour_X[name], colour_y,
                                        label=f"{name} COLOR")
        weights[name] = {"shape": W_shape, "color": W_colour}

    return weights, (shape_X, shape_y, colour_X, colour_y)

# Plots the l1-norm of the top k columns of the classifier matrix

def plot_channel_weights(W, layer, cat_names, top_k=15):

    fig, axes = plt.subplots(1, 4, figsize=(14, 3), sharey=False)
    for ci, ax in enumerate(axes):
        top = np.argsort(np.abs(W[ci]))[::-1][:top_k]
        ax.bar(range(top_k), W[ci][top])
        name = cat_names[ci] 
        ax.set_title(f"{name}: top {top_k} channels")
        ax.set_xlabel("channel idx")
    fig.suptitle(f"{layer}: linear probe channel weights")
    fig.tight_layout()
    plt.show()
    return {ci: np.argsort(np.abs(W[ci]))[::-1][:top_k].tolist()
            for ci in range(W.shape[0])}

# zeroing one channel of a conv activation 
def ablate_channel(model, layer_dict, block, channels, x, y):
    model.eval()
    handles = []
    mod = layer_dict[block]

    og_pred = model(x.to(device)).detach().cpu().numpy()

    def ablate_channel_hook(module, inp, out):
        out[:, channels] = 0            # or out[:, ch] = out[:, ch].mean()
        return out

    handles.append(mod.register_forward_hook(ablate_channel_hook))

    pred = model(x.to(device)).detach().cpu().numpy()

    for h in handles:
        h.remove()

    print(f"Original prediction: {og_pred} --> Ablated prediction: {pred}, Ground truth: {y}")

    return pred, y