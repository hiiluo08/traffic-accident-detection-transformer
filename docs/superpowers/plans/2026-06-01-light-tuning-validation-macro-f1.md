# Light Tuning Validation Macro-F1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add light tuning to `latest.ipynb` by saving a second checkpoint based on validation macro-F1 and evaluating test with the validation-selected binary threshold, without changing Phase 1, model architecture, optimizer, scheduler, or loss logic.

**Architecture:** Keep the existing training cell as the single owner of Phase 2 training. Add small helper functions that collect validation/test probabilities in eval mode, sweep binary thresholds on validation, save the best macro-F1 checkpoint, and use that checkpoint/threshold for final test evaluation.

**Tech Stack:** Jupyter Notebook, Python, PyTorch, scikit-learn metrics, NumPy, h5py.

---

## File Structure

- Modify: `latest.ipynb`
  - Cell `J0KCyrdxKBqj`: Phase 2 train/evaluate cell.
  - No new files required.
  - Existing final post-hoc cell remains optional and can reuse the new checkpoint/threshold outputs.

### Task 1: Add validation threshold metric helpers

**Files:**
- Modify: `latest.ipynb`, cell id `J0KCyrdxKBqj`

- [ ] **Step 1: Add helper functions before the training loop**

Insert these helper functions after `evaluate_sota_pipeline` and before the training setup block:

```python
@torch.no_grad()
def collect_eval_probs(model, loader, device, tta_steps=1):
    was_training = model.training
    model.eval()

    all_labels, all_bin_probs, all_cls_probs = [], [], []
    for feats, _, _, cls_lbl, mask, _, _ in tqdm(loader, desc="[Val Metrics]"):
        feats, mask = feats.to(device), mask.to(device)
        avg_cls_logits = torch.zeros((feats.size(0), NUM_CLASSES), device=device)
        avg_bin_logits = torch.zeros((feats.size(0), 1), device=device)

        for _ in range(tta_steps):
            model.eval()
            _, _, cls_logits, binary_logits, _ = model(feats, src_key_padding_mask=mask)
            avg_cls_logits += cls_logits
            avg_bin_logits += binary_logits

        all_labels.extend(cls_lbl.cpu().numpy().tolist())
        all_bin_probs.extend(torch.sigmoid(avg_bin_logits / tta_steps).squeeze(-1).cpu().numpy().tolist())
        all_cls_probs.extend(torch.softmax(avg_cls_logits / tta_steps, dim=1).cpu().numpy().tolist())

    if was_training:
        model.train()

    return (
        np.array(all_labels, dtype=np.int64),
        np.array(all_bin_probs, dtype=np.float32),
        np.array(all_cls_probs, dtype=np.float32),
    )


def predict_with_binary_threshold(bin_probs, cls_probs, threshold):
    return np.array([
        4 if bin_probs[i] > threshold else int(np.argmax(cls_probs[i, :4]))
        for i in range(len(bin_probs))
    ], dtype=np.int64)


def sweep_binary_threshold(labels, bin_probs, cls_probs, thresholds):
    best = {
        'threshold': float(OPTIMAL_BINARY_THRESHOLD),
        'accuracy': 0.0,
        'macro_f1': 0.0,
        'weighted_f1': 0.0,
    }

    for th in thresholds:
        preds = predict_with_binary_threshold(bin_probs, cls_probs, th)
        acc = accuracy_score(labels, preds)
        macro_f1 = f1_score(labels, preds, average='macro', zero_division=0)
        weighted_f1 = f1_score(labels, preds, average='weighted', zero_division=0)

        if (macro_f1, acc) > (best['macro_f1'], best['accuracy']):
            best = {
                'threshold': float(th),
                'accuracy': float(acc),
                'macro_f1': float(macro_f1),
                'weighted_f1': float(weighted_f1),
            }

    return best
```

- [ ] **Step 2: Add required metric imports**

Ensure this line exists in the same cell import section:

```python
from sklearn.metrics import classification_report, accuracy_score, f1_score
```

### Task 2: Save a macro-F1 checkpoint during training

**Files:**
- Modify: `latest.ipynb`, cell id `J0KCyrdxKBqj`

- [ ] **Step 1: Add tuning constants before the training loop**

Add these constants near the other hyperparameters:

```python
VAL_THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
VAL_METRIC_TTA_STEPS = 1
LOSS_CKPT_PATH = os.path.join(CKPT_DIR, 'sota_pcgrad_osd_ard_model.pth')
MACRO_F1_CKPT_PATH = os.path.join(CKPT_DIR, 'sota_pcgrad_osd_ard_macro_f1_model.pth')
```

- [ ] **Step 2: Track best macro-F1 state**

Before `for epoch in range(MAX_EPOCHS):`, initialize:

```python
best_val_macro_f1 = -1.0
best_val_macro_threshold = OPTIMAL_BINARY_THRESHOLD
best_val_macro_acc = 0.0
```

- [ ] **Step 3: Compute validation threshold metrics each epoch**

After `v_loss, v_acc = validate_v6(...)`, add:

```python
val_labels, val_bin_probs, val_cls_probs = collect_eval_probs(
    model, val_loader, device, tta_steps=VAL_METRIC_TTA_STEPS
)
val_threshold_metrics = sweep_binary_threshold(
    val_labels, val_bin_probs, val_cls_probs, VAL_THRESHOLD_GRID
)
```

- [ ] **Step 4: Print validation macro-F1 metrics**

After the existing epoch print, add:

```python
print(
    f"          VAL Macro-F1: {val_threshold_metrics['macro_f1']:.4f} "
    f"Acc@best-th: {val_threshold_metrics['accuracy']:.4f} "
    f"Best-th: {val_threshold_metrics['threshold']:.2f}"
)
```

- [ ] **Step 5: Save macro-F1 checkpoint**

After the existing val-loss checkpoint block, add:

```python
if val_threshold_metrics['macro_f1'] > best_val_macro_f1:
    best_val_macro_f1 = val_threshold_metrics['macro_f1']
    best_val_macro_threshold = val_threshold_metrics['threshold']
    best_val_macro_acc = val_threshold_metrics['accuracy']
    torch.save({
        'model_state': model.state_dict(),
        'best_threshold': best_val_macro_threshold,
        'best_val_macro_f1': best_val_macro_f1,
        'best_val_acc_at_threshold': best_val_macro_acc,
    }, MACRO_F1_CKPT_PATH)
    print(
        f"  => [✓] Đã lưu mô hình tốt nhất theo Val Macro-F1 "
        f"({best_val_macro_f1:.4f}, threshold={best_val_macro_threshold:.2f})"
    )
```

### Task 3: Evaluate test with macro-F1 checkpoint and validation threshold

**Files:**
- Modify: `latest.ipynb`, cell id `J0KCyrdxKBqj`

- [ ] **Step 1: Replace final checkpoint load**

Replace:

```python
model.load_state_dict(torch.load(os.path.join(CKPT_DIR, 'sota_pcgrad_osd_ard_model.pth'))['model_state'])
evaluate_sota_pipeline(model, H5_INPUT_PATH, splits_ready['test'], device, tta_steps=TTA_STEPS)
```

with:

```python
if os.path.exists(MACRO_F1_CKPT_PATH):
    best_ckpt = torch.load(MACRO_F1_CKPT_PATH, map_location=device)
    model.load_state_dict(best_ckpt['model_state'])
    best_val_macro_threshold = float(best_ckpt.get('best_threshold', best_val_macro_threshold))
    BINARY_THRESHOLDS = [best_val_macro_threshold]
    print(
        f"[INFO] Đánh giá test bằng checkpoint Val Macro-F1 tốt nhất "
        f"và threshold validation = {best_val_macro_threshold:.2f}"
    )
else:
    model.load_state_dict(torch.load(LOSS_CKPT_PATH, map_location=device)['model_state'])
    BINARY_THRESHOLDS = [OPTIMAL_BINARY_THRESHOLD]
    print("[INFO] Không tìm thấy macro-F1 checkpoint, fallback về checkpoint Val Loss và threshold mặc định.")

evaluate_sota_pipeline(model, H5_INPUT_PATH, splits_ready['test'], device, tta_steps=TTA_STEPS)
```

### Task 4: Validate notebook edits

**Files:**
- Read: `latest.ipynb`

- [ ] **Step 1: Validate notebook JSON**

Run:

```powershell
python -c "import json; json.load(open('latest.ipynb', encoding='utf-8')); print('OK')"
```

Expected:

```text
OK
```

- [ ] **Step 2: Compile the edited training cell**

Run:

```powershell
@'
import json
nb=json.load(open('latest.ipynb', encoding='utf-8'))
cell=next(c for c in nb['cells'] if c.get('id')=='J0KCyrdxKBqj')
compile(''.join(cell.get('source','')), 'cell J0KCyrdxKBqj', 'exec')
print('OK')
'@ | python -
```

Expected:

```text
OK
```

- [ ] **Step 3: Verify key snippets exist**

Run a script that confirms these strings are present:

```python
collect_eval_probs
sweep_binary_threshold
VAL_THRESHOLD_GRID
MACRO_F1_CKPT_PATH
best_val_macro_threshold
BINARY_THRESHOLDS = [best_val_macro_threshold]
```

Expected:

```text
OK
```

### Task 5: Review and report

**Files:**
- Inspect: `latest.ipynb`

- [ ] **Step 1: Run code review**

Use the code reviewer to check the edited cell for correctness and non-invasive scope.

- [ ] **Step 2: Run test suite**

Run:

```powershell
python -m pytest
```

Expected in this repo:

```text
collected 0 items
```

Report that pytest has no collected tests rather than claiming tests pass.

---

## Self-Review

- Spec coverage: Plan adds validation macro-F1 checkpointing and validation-selected threshold for test evaluation while preserving Phase 1, model architecture, loss, optimizer, and scheduler.
- Placeholder scan: No placeholders remain.
- Type consistency: Helpers use existing `NUM_CLASSES`, `OPTIMAL_BINARY_THRESHOLD`, `TTA_STEPS`, `val_loader`, `model`, and `device` already defined in the training cell.
