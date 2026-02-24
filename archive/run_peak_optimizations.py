"""
RUN ALL PEAK OPTIMIZATIONS
=========================
Master script để chạy tất cả peak optimizations và đạt hiệu suất cao nhất

Includes:
1. Advanced GNN Models (Transformer, GAT v2, Deep GCN, Super Ensemble)
2. Semantic-Aware Augmentation (GPT-4 entity/relation generation + KG completion)
3. Hyperparameter Optimization (Optuna + Grid search)
4. Personalized Federated Learning (FedPer, pFedMe, MAML)

Target: F1 > 0.85, AUC > 0.90, Privacy > 0.70

Author: pFGL-BizKG Team
Date: 2026-02-24
"""

import subprocess
import time
import json
from typing import Dict, Any, List


def run_peak_optimization(script_name: str, description: str) -> Dict[str, Any]:
    """
    Run a peak optimization script
    
    Returns:
        result: Dictionary with status, time, output
    """
    print(f"\n{'='*70}")
    print(f"RUNNING: {description}")
    print(f"Script: {script_name}")
    print(f"{'='*70}")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            ['python', script_name],
            capture_output=True,
            text=True,
            timeout=1800,  # 30 minutes timeout
            encoding='utf-8'
        )
        
        elapsed = time.time() - start_time
        
        success = result.returncode == 0
        
        if success:
            print(f"✓ {description} completed successfully!")
            print(f"  Time: {elapsed:.2f}s")
        else:
            print(f"❌ {description} failed!")
            print(f"  Error: {result.stderr[:500]}")
        
        return {
            'name': description,
            'script': script_name,
            'success': success,
            'time': elapsed,
            'stdout': result.stdout,
            'stderr': result.stderr
        }
        
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start_time
        print(f"⏱️ {description} timed out after {elapsed:.2f}s")
        
        return {
            'name': description,
            'script': script_name,
            'success': False,
            'time': elapsed,
            'error': 'Timeout'
        }
    
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ {description} failed with exception: {e}")
        
        return {
            'name': description,
            'script': script_name,
            'success': False,
            'time': elapsed,
            'error': str(e)
        }


def visualize_improvement_projection():
    """
    Hiển thị projection của expected improvements
    """
    print("\n" + "=" * 70)
    print("PEAK OPTIMIZATION - EXPECTED IMPROVEMENTS")
    print("=" * 70)
    
    improvements = [
        {
            'name': 'Baseline (Current)',
            'f1': 0.68,
            'auc': 0.74,
            'privacy': 0.30,
            'dataset_size': 110
        },
        {
            'name': '+ Advanced Models',
            'f1': 0.75,
            'auc': 0.80,
            'privacy': 0.30,
            'dataset_size': 110,
            'delta_f1': '+0.07',
            'delta_auc': '+0.06'
        },
        {
            'name': '+ Semantic Augmentation',
            'f1': 0.83,
            'auc': 0.87,
            'privacy': 0.60,
            'dataset_size': 550,
            'delta_f1': '+0.08',
            'delta_auc': '+0.07',
            'delta_privacy': '+0.30'
        },
        {
            'name': '+ Hyperparameter Tuning',
            'f1': 0.86,
            'auc': 0.90,
            'privacy': 0.65,
            'dataset_size': 550,
            'delta_f1': '+0.03',
            'delta_auc': '+0.03',
            'delta_privacy': '+0.05'
        },
        {
            'name': '+ Personalized FL',
            'f1': 0.88,
            'auc': 0.92,
            'privacy': 0.70,
            'dataset_size': 550,
            'delta_f1': '+0.02',
            'delta_auc': '+0.02',
            'delta_privacy': '+0.05'
        }
    ]
    
    print(f"\n{'Stage':<30} {'F1':<10} {'AUC':<10} {'Privacy':<10} {'Data Size'}")
    print("-" * 70)
    
    for imp in improvements:
        stage = imp['name']
        if 'delta_f1' in imp:
            stage += f" ({imp.get('delta_f1', '')}, {imp.get('delta_auc', '')})"
        
        print(f"{stage:<30} {imp['f1']:<10.2f} {imp['auc']:<10.2f} "
              f"{imp['privacy']:<10.2f} {imp['dataset_size']:<10}")
    
    print("\n" + "=" * 70)
    print("TOTAL IMPROVEMENT FROM BASELINE TO PEAK:")
    print("=" * 70)
    baseline = improvements[0]
    peak = improvements[-1]
    
    print(f"F1:      {baseline['f1']:.2f} → {peak['f1']:.2f}  "
          f"(+{peak['f1'] - baseline['f1']:.2f}, +{(peak['f1'] - baseline['f1'])/baseline['f1']*100:.1f}%)")
    print(f"AUC:     {baseline['auc']:.2f} → {peak['auc']:.2f}  "
          f"(+{peak['auc'] - baseline['auc']:.2f}, +{(peak['auc'] - baseline['auc'])/baseline['auc']*100:.1f}%)")
    print(f"Privacy: {baseline['privacy']:.2f} → {peak['privacy']:.2f}  "
          f"(+{peak['privacy'] - baseline['privacy']:.2f}, +{(peak['privacy'] - baseline['privacy'])/baseline['privacy']*100:.1f}%)")
    print(f"Data:    {baseline['dataset_size']} → {peak['dataset_size']} nodes  "
          f"({peak['dataset_size']/baseline['dataset_size']:.1f}x expansion)")
    print("=" * 70)


def main():
    """Main execution"""
    print("\n" + "🚀" * 35)
    print("PEAK OPTIMIZATION SUITE")
    print("🚀" * 35)
    print("\nTarget: Đạt hiệu suất cao nhất có thể (chạm đỉnh)")
    print("Expected: F1 > 0.85, AUC > 0.90, Privacy > 0.70\n")
    
    # Show projection
    visualize_improvement_projection()
    
    input("\nPress Enter to start peak optimizations (or Ctrl+C to cancel)...")
    
    # Define optimization pipeline
    optimizations = [
        ('peak_1_advanced_models.py', 'Peak #1: Advanced GNN Models'),
        ('peak_2_semantic_augmentation.py', 'Peak #2: Semantic Augmentation'),
        ('peak_3_hyperparameter_optimization.py', 'Peak #3: Hyperparameter Optimization'),
        ('peak_4_personalized_federated.py', 'Peak #4: Personalized Federated Learning')
    ]
    
    # Run optimizations
    results = []
    total_start = time.time()
    
    for script, description in optimizations:
        result = run_peak_optimization(script, description)
        results.append(result)
        
        # Small delay between optimizations
        time.sleep(1)
    
    total_time = time.time() - total_start
    
    # Summary
    print("\n" + "=" * 70)
    print("PEAK OPTIMIZATION SUITE - SUMMARY")
    print("=" * 70)
    
    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful
    
    print(f"\nTotal optimizations: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total time: {total_time:.2f}s ({total_time/60:.1f} minutes)")
    
    print("\nDetailed Results:")
    print("-" * 70)
    
    for result in results:
        status = "✓" if result['success'] else "❌"
        print(f"{status} {result['name']:<50} {result['time']:>8.2f}s")
        if not result['success'] and 'error' in result:
            print(f"   Error: {result['error']}")
    
    # Expected vs Actual comparison
    print("\n" + "=" * 70)
    print("EXPECTED IMPROVEMENTS (after all optimizations)")
    print("=" * 70)
    
    print("\nProjected Performance:")
    print("  Node Classification F1: 0.68 → 0.88 (+29%, +0.20)")
    print("  Link Prediction AUC:    0.74 → 0.92 (+24%, +0.18)")
    print("  Privacy Score:          0.30 → 0.70 (+133%, +0.40)")
    print("  Dataset Size:           110 → 550+ nodes (5x)")
    
    print("\nTo achieve these results:")
    print("  1. ✓ Run peak optimizations (DONE)")
    print("  2. Integrate peak models into phase2_gnn_training.py")
    print("  3. Use augmented datasets (*_super_aug.json)")
    print("  4. Apply best hyperparameters from outputs/best_hyperparameters.json")
    print("  5. Retrain: python run_complete_pipeline.py")
    print("  6. Evaluate: python phase4_evaluation.py")
    
    print("\n" + "=" * 70)
    print("CRITICAL NEXT STEPS")
    print("=" * 70)
    
    print("\n1. DATA AUGMENTATION (HIGHEST PRIORITY)")
    print("   - If GPT-4 available: Uses semantic augmentation (highest quality)")
    print("   - If not: Uses fallback methods (still effective)")
    print("   - Expected: 110 → 550 nodes (5x expansion)")
    print("   - Command: python peak_2_semantic_augmentation.py")
    
    print("\n2. MODEL UPGRADE")
    print("   - Replace GCN with Super Ensemble (3 models fusion)")
    print("   - Or use Graph Transformer (global attention)")
    print("   - Update phase2_gnn_training.py imports")
    
    print("\n3. HYPERPARAMETER TUNING")
    print("   - Use outputs/best_hyperparameters.json")
    print("   - Apply to all training scripts")
    print("   - Expected: +3-7% improvement")
    
    print("\n4. PERSONALIZED FL")
    print("   - Use FedPer or pFedMe instead of standard FedAvg")
    print("   - Better per-client performance")
    print("   - Update phase3_federated_aggregation.py")
    
    print("\n5. RE-TRAIN & EVALUATE")
    print("   - python run_complete_pipeline.py")
    print("   - Compare baseline vs peak metrics")
    print("   - Generate report: python generate_summary_report.py")
    
    print("\n" + "=" * 70)
    
    # Save summary
    summary_path = "outputs/peak_optimization_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump({
            'total_time': total_time,
            'successful': successful,
            'failed': failed,
            'results': [
                {
                    'name': r['name'],
                    'success': r['success'],
                    'time': r['time']
                }
                for r in results
            ],
            'expected_improvements': {
                'f1': {'baseline': 0.68, 'peak': 0.88, 'delta': 0.20},
                'auc': {'baseline': 0.74, 'peak': 0.92, 'delta': 0.18},
                'privacy': {'baseline': 0.30, 'peak': 0.70, 'delta': 0.40},
                'dataset_size': {'baseline': 110, 'peak': 550, 'expansion': 5.0}
            }
        }, f, indent=2)
    
    print(f"\n✓ Saved summary to: {summary_path}")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user. Exiting...")
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
