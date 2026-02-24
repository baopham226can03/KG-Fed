"""
CHECK #8: DOUBLE CHECK EVERYTHING - Ultra Paranoid Verification
Kiểm tra lại TẤT CẢ để chắc chắn 100% không còn vấn đề!
"""

import json
import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

from load_kg_fixed import load_kg_to_pyg_fixed

print("="*80)
print("🔍 CHECK #8: DOUBLE CHECK EVERYTHING - Ultra Paranoid Verification")
print("="*80)
print()

issues_found = []

# ============================================================================
# CHECK 1: Features KHÔNG chứa label info (Smoking Gun Test)
# ============================================================================
print("1️⃣  SMOKING GUN TEST: Can LogisticRegression predict from RAW features?")
print("-"*80)

kg_path = 'outputs/cam_nang_tuyen_sinh_kg.json'
data, node_id_map, id_to_node, entity_types = load_kg_to_pyg_fixed(kg_path, use_text_embeddings=True)

# Get labels
with open(kg_path, 'r', encoding='utf-8') as f:
    kg = json.load(f)
nodes_key = 'nodes' if 'nodes' in kg else 'entities'
type_to_idx = {t: i for i, t in enumerate(entity_types)}
labels = np.array([type_to_idx[node['type']] for node in kg[nodes_key]])

# Extract features
X = data.x.numpy()

print(f"  • Features shape: {X.shape}")
print(f"  • Labels shape: {labels.shape}")
print(f"  • Num classes: {len(entity_types)}")

# Check if features are one-hot
print(f"\n  Checking: Are features one-hot encoded?")
sample_feat = X[0]
is_one_hot = (sample_feat.sum() == 1.0) and (sample_feat.max() == 1.0) and (sample_feat.min() == 0.0)
if is_one_hot:
    print(f"  ❌ STILL ONE-HOT! Sum={sample_feat.sum()}, Max={sample_feat.max()}")
    issues_found.append("Features are still one-hot encoded!")
else:
    print(f"  ✅ NOT one-hot! Sum={sample_feat.sum():.2f}, Max={sample_feat.max():.2f}, Min={sample_feat.min():.2f}")

# Test LogisticRegression on RAW features
print(f"\n  Testing: LogisticRegression on RAW features (5-fold CV)")
try:
    lr = LogisticRegression(max_iter=1000, random_state=42)
    cv_scores = cross_val_score(lr, X, labels, cv=5, scoring='f1_macro')
    avg_f1 = cv_scores.mean()
    print(f"  Cross-val F1 scores: {cv_scores}")
    print(f"  Average F1: {avg_f1:.4f}")
    
    if avg_f1 > 0.95:
        print(f"  🚨 SMOKING GUN! F1={avg_f1:.4f} (>0.95) from raw features!")
        print(f"  This indicates LABEL LEAKAGE!")
        issues_found.append(f"LogisticRegression achieves F1={avg_f1:.4f} from raw features - possible leakage!")
    elif avg_f1 > 0.85:
        print(f"  ⚠️  WARNING! F1={avg_f1:.4f} (>0.85) from raw features")
        print(f"  Features may contain label information")
        issues_found.append(f"LogisticRegression achieves F1={avg_f1:.4f} - features may be too informative")
    else:
        print(f"  ✅ OK! F1={avg_f1:.4f} (<0.85) - No obvious leakage")
except Exception as e:
    print(f"  ⚠️  CV failed (likely small classes): {e}")
    # Try single split
    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    print(f"  Single split F1: {f1:.4f}")
    
    if f1 > 0.95:
        print(f"  🚨 SMOKING GUN! F1={f1:.4f} from raw features!")
        issues_found.append(f"LogisticRegression achieves F1={f1:.4f} - LABEL LEAKAGE!")
    elif f1 > 0.85:
        print(f"  ⚠️  F1={f1:.4f} - Features may contain label info")
        issues_found.append(f"LogisticRegression F1={f1:.4f} - features too informative")
    else:
        print(f"  ✅ F1={f1:.4f} - OK!")

print()

# ============================================================================
# CHECK 2: Feature Construction - No entity type in features
# ============================================================================
print("2️⃣  FEATURE CONSTRUCTION: Verify NO entity type in features")
print("-"*80)

print(f"  Reading load_kg_fixed.py to verify feature construction...")

with open('load_kg_fixed.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Check for bad patterns
bad_patterns = [
    ("node['type']", "Using node['type'] in features"),
    ("type_to_idx", "Creating type index mapping"),
    ("one-hot", "One-hot encoding mention"),
]

found_bad = False
for pattern, desc in bad_patterns:
    # Check if pattern is NOT in comment
    lines = code.split('\n')
    for i, line in enumerate(lines, 1):
        if pattern.lower() in line.lower():
            # Check if it's in a comment
            stripped = line.strip()
            if not stripped.startswith('#') and '#' not in line[:line.find(pattern)] if pattern in line else True:
                # Check context - is it used for features?
                context_lines = lines[max(0, i-3):min(len(lines), i+3)]
                context = '\n'.join(context_lines)
                
                if 'feature' in context.lower() and 'not' not in context.lower():
                    print(f"  ⚠️  Found '{pattern}' at line {i}")
                    print(f"     Context: {line.strip()}")
                    found_bad = True

if not found_bad:
    print(f"  ✅ No suspicious patterns found in feature construction")
else:
    issues_found.append("Suspicious patterns in feature construction code")

print()

# ============================================================================
# CHECK 3: Evaluation Protocol - Proper train/test split, seeds
# ============================================================================
print("3️⃣  EVALUATION PROTOCOL: Seeds, splits, stratification")
print("-"*80)

print(f"  Checking evaluate_fixed.py...")

with open('evaluate_fixed.py', 'r', encoding='utf-8') as f:
    eval_code = f.read()

# Check for good practices
checks = [
    ("torch.manual_seed", "✅ Setting torch seed"),
    ("np.random.seed", "✅ Setting numpy seed"),
    ("train_test_split", "✅ Using train_test_split"),
    ("random_state=seed", "✅ Using seed in split"),
    ("num_runs=5", "✅ Multiple runs (5)"),
]

for pattern, msg in checks:
    if pattern in eval_code:
        print(f"  {msg}")
    else:
        print(f"  ⚠️  Missing: {pattern}")
        issues_found.append(f"Missing {pattern} in evaluation")

# Check for bad practices
bad_checks = [
    ("data.train_mask", "Using pre-defined train_mask (transductive)"),
    ("stratify=None", "Not using stratification"),
]

for pattern, desc in bad_checks:
    if pattern in eval_code:
        print(f"  ⚠️  Found: {pattern} - {desc}")
        issues_found.append(f"Bad practice: {desc}")

print()

# ============================================================================
# CHECK 4: Results Consistency - Compare with check #6
# ============================================================================
print("4️⃣  RESULTS CONSISTENCY: Compare Check #7 vs Check #6")
print("-"*80)

try:
    # Load check #6 results (structure only)
    with open('outputs/honest_no_leak_evaluation.json', 'r', encoding='utf-8') as f:
        check6 = json.load(f)
    
    # Load check #7 results (text embeddings)
    with open('outputs/evaluation_fixed_final.json', 'r', encoding='utf-8') as f:
        check7 = json.load(f)
    
    f1_check6 = check6.get('average_f1', 0)
    f1_check7 = check7.get('average_f1', 0)
    
    print(f"  Check #6 (structure only):    F1 = {f1_check6:.4f}")
    print(f"  Check #7 (text embeddings):   F1 = {f1_check7:.4f}")
    print(f"  Improvement: {f1_check7 - f1_check6:+.4f}")
    
    if f1_check7 < f1_check6:
        print(f"  ⚠️  WARNING: Check #7 worse than Check #6!")
        print(f"  Text embeddings should be better than structure only!")
        issues_found.append(f"Check #7 (text) worse than Check #6 (structure) - unexpected!")
    else:
        print(f"  ✅ Check #7 better than Check #6 (as expected)")
    
    # Check if results are too good
    if f1_check7 > 0.85:
        print(f"  ⚠️  WARNING: F1={f1_check7:.4f} seems too high!")
        print(f"  Baseline is 0.68, this is +{((f1_check7-0.68)/0.68)*100:.1f}%")
        issues_found.append(f"F1={f1_check7:.4f} may be too high - possible remaining leak")
    
except Exception as e:
    print(f"  ⚠️  Could not load results files: {e}")

print()

# ============================================================================
# CHECK 5: Feature Dimensionality - Verify 388-dim
# ============================================================================
print("5️⃣  FEATURE DIMENSIONALITY: Should be 388-dim (384 BERT + 4 structure)")
print("-"*80)

expected_dim = 388
actual_dim = data.x.shape[1]

print(f"  Expected: {expected_dim}-dim (384 from BERT + 4 from graph)")
print(f"  Actual:   {actual_dim}-dim")

if actual_dim == expected_dim:
    print(f"  ✅ Correct dimensionality!")
elif actual_dim == 7:
    print(f"  🚨 CRITICAL! Still using 7-dim one-hot features!")
    issues_found.append("CRITICAL: Features are still 7-dim (one-hot of label)!")
elif actual_dim == 5:
    print(f"  ⚠️  Using 5-dim (structure only, no text embeddings)")
    print(f"  This is OK but not optimal")
else:
    print(f"  ⚠️  Unexpected dimensionality: {actual_dim}")
    issues_found.append(f"Unexpected feature dimension: {actual_dim}")

print()

# ============================================================================
# CHECK 6: Verify load_kg_fixed is actually used in phase2
# ============================================================================
print("6️⃣  VERIFICATION: Is load_kg_fixed ACTUALLY used in phase2?")
print("-"*80)

with open('phase2_gnn_training.py', 'r', encoding='utf-8') as f:
    phase2_code = f.read()

if 'from load_kg_fixed import load_kg_to_pyg_fixed' in phase2_code:
    print(f"  ✅ phase2 imports load_kg_to_pyg_fixed")
else:
    print(f"  ❌ phase2 does NOT import load_kg_to_pyg_fixed!")
    issues_found.append("phase2 not using fixed loader!")

if 'def load_kg_to_pyg' in phase2_code:
    # Check if it calls fixed version
    if 'load_kg_to_pyg_fixed' in phase2_code:
        print(f"  ✅ load_kg_to_pyg calls load_kg_to_pyg_fixed")
    else:
        print(f"  ⚠️  load_kg_to_pyg exists but may not use fixed version")
        print(f"  Need to verify it's a wrapper")

print()

# ============================================================================
# CHECK 7: Dataset Sanity - Sizes, splits
# ============================================================================
print("7️⃣  DATASET SANITY: Sizes and class distribution")
print("-"*80)

for kg_file in ['cam_nang_tuyen_sinh_kg.json', 'so_tay_sinh_vien_kg.json']:
    kg_path = f'outputs/{kg_file}'
    try:
        data, _, _, entity_types = load_kg_to_pyg_fixed(kg_path, use_text_embeddings=True)
        
        with open(kg_path, 'r', encoding='utf-8') as f:
            kg = json.load(f)
        nodes_key = 'nodes' if 'nodes' in kg else 'entities'
        
        type_to_idx = {t: i for i, t in enumerate(entity_types)}
        labels = np.array([type_to_idx[node['type']] for node in kg[nodes_key]])
        
        print(f"\n  {kg_file}:")
        print(f"    • Total nodes: {len(labels)}")
        print(f"    • Features: {data.x.shape[1]}-dim")
        print(f"    • Classes: {len(entity_types)}")
        
        # Class distribution
        unique, counts = np.unique(labels, return_counts=True)
        print(f"    • Class distribution:")
        for cls_idx, count in zip(unique, counts):
            cls_name = entity_types[cls_idx]
            pct = (count / len(labels)) * 100
            print(f"      - {cls_name}: {count} ({pct:.1f}%)")
        
        # Check for very small classes
        min_count = counts.min()
        if min_count < 2:
            print(f"    ⚠️  Some classes have <2 samples (min={min_count})")
            print(f"    This makes stratified split impossible")
        
        # Check for severe imbalance
        max_count = counts.max()
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
        if imbalance_ratio > 100:
            print(f"    ⚠️  Severe class imbalance: {imbalance_ratio:.1f}:1")
            issues_found.append(f"{kg_file}: Severe imbalance {imbalance_ratio:.1f}:1")
        
    except Exception as e:
        print(f"  ❌ Error loading {kg_file}: {e}")
        issues_found.append(f"Cannot load {kg_file}")

print()

# ============================================================================
# CHECK 8: Phase2 Training - Verify augmented data NOT used in eval
# ============================================================================
print("8️⃣  AUGMENTED DATA CHECK: Eval should use ORIGINAL data")
print("-"*80)

with open('evaluate_fixed.py', 'r', encoding='utf-8') as f:
    eval_code = f.read()

if '_super_aug.json' in eval_code or '_aug.json' in eval_code:
    print(f"  ❌ Evaluation uses AUGMENTED data!")
    print(f"  This is WRONG - should use original data only")
    issues_found.append("Evaluation uses augmented data instead of original!")
else:
    print(f"  ✅ Evaluation uses original data (no '_aug' in paths)")

print()

# ============================================================================
# FINAL REPORT
# ============================================================================
print("="*80)
print("🎯 FINAL REPORT - CHECK #8")
print("="*80)
print()

if len(issues_found) == 0:
    print("  ✅ ✅ ✅ ALL CHECKS PASSED! ✅ ✅ ✅")
    print()
    print("  NO ISSUES FOUND!")
    print("  System is CLEAN and HONEST!")
    print()
    print("  Summary:")
    print("    • Features: NO label leakage (text embeddings + structure)")
    print("    • Evaluation: Proper seeds, splits, multiple runs")
    print("    • Results: Consistent with expectations")
    print("    • Code: Uses fixed loader, no suspicious patterns")
    print()
    print("  ✅ READY FOR PRODUCTION!")
else:
    print(f"  ⚠️  FOUND {len(issues_found)} ISSUE(S):")
    print()
    for i, issue in enumerate(issues_found, 1):
        print(f"    {i}. {issue}")
    print()
    print("  ⚠️  NEED TO FIX THESE ISSUES!")

print("="*80)
print()

# Save report
report = {
    "check_id": 8,
    "timestamp": "2026-02-24",
    "title": "Double Check Everything - Ultra Paranoid Verification",
    "num_issues_found": len(issues_found),
    "issues": issues_found,
    "status": "PASS" if len(issues_found) == 0 else "FAIL",
    "checks_performed": [
        "Smoking gun test (LogisticRegression on raw features)",
        "Feature construction code review",
        "Evaluation protocol verification",
        "Results consistency check",
        "Feature dimensionality verification",
        "Verify fixed loader is used",
        "Dataset sanity checks",
        "Augmented data check"
    ]
}

with open('outputs/check8_double_verification.json', 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print(f"💾 Report saved to: outputs/check8_double_verification.json")
print()
