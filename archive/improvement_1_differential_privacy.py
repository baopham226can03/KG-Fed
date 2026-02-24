"""
IMPROVEMENT 1: Differential Privacy
Add Gaussian noise to federated aggregation for privacy protection

Expected Impact:
- Privacy Score: 0.30 → 0.50-0.65 (+0.20-0.35)
- Node Classification: 0.68 → 0.63-0.66 (-0.02-0.05) - slight degradation acceptable
- Link Prediction: 0.74 → 0.71-0.73 (-0.01-0.03)
"""

import json
import numpy as np
from scipy.stats import norm


class DifferentialPrivacy:
    """
    Implement Differential Privacy via Gaussian Mechanism
    
    Based on: (ε, δ)-DP
    - ε (epsilon): privacy budget (smaller = more private)
    - δ (delta): probability of privacy breach
    """
    
    def __init__(self, epsilon=1.0, delta=1e-5, sensitivity=1.0):
        """
        Args:
            epsilon: Privacy budget (recommend: 0.5-2.0)
            delta: Failure probability (recommend: 1e-5)
            sensitivity: L2 sensitivity of query (default: 1.0)
        """
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity
        self.sigma = self._compute_noise_scale()
        
        print(f"📊 Differential Privacy Configuration:")
        print(f"   • Epsilon (ε): {epsilon}")
        print(f"   • Delta (δ): {delta}")
        print(f"   • Sensitivity: {sensitivity}")
        print(f"   • Noise scale (σ): {self.sigma:.4f}")
    
    def _compute_noise_scale(self):
        """
        Compute Gaussian noise scale for (ε, δ)-DP
        σ = sqrt(2 * log(1.25/δ)) * (sensitivity / ε)
        """
        sigma = np.sqrt(2 * np.log(1.25 / self.delta)) * (self.sensitivity / self.epsilon)
        return sigma
    
    def add_noise(self, data, clip_norm=None):
        """
        Add Gaussian noise to data
        
        Args:
            data: numpy array or list
            clip_norm: Optional L2 norm clipping threshold
        
        Returns:
            Noisy data
        """
        data = np.array(data)
        
        # Optional: Gradient clipping for bounded sensitivity
        if clip_norm is not None:
            norm = np.linalg.norm(data)
            if norm > clip_norm:
                data = data * (clip_norm / norm)
        
        # Add Gaussian noise
        noise = np.random.normal(0, self.sigma, data.shape)
        noisy_data = data + noise
        
        return noisy_data
    
    def add_noise_to_aggregation(self, aggregated_data, clip_norm=10.0):
        """
        Apply DP to federated aggregation results
        
        Args:
            aggregated_data: Dict containing aggregated results
            clip_norm: Clipping threshold for embeddings
        
        Returns:
            DP-protected aggregated data
        """
        protected_data = aggregated_data.copy()
        
        print("\n🔒 Applying Differential Privacy...")
        
        # Protect spectral summary
        if 'aggregated_spectral_summary' in protected_data:
            spectral = protected_data['aggregated_spectral_summary']
            
            # Add noise to eigenvalues
            if 'eigenvalues' in spectral:
                original_eigenvalues = np.array(spectral['eigenvalues'])
                noisy_eigenvalues = self.add_noise(original_eigenvalues, clip_norm=None)
                spectral['eigenvalues'] = noisy_eigenvalues.tolist()
                
                noise_magnitude = np.linalg.norm(noisy_eigenvalues - original_eigenvalues)
                print(f"   • Eigenvalues noise: {noise_magnitude:.6f}")
        
        # Protect structure proxies (most important for privacy!)
        if 'aggregated_structure_proxies' in protected_data:
            proxies = protected_data['aggregated_structure_proxies']
            
            if 'class_wise_stats' in proxies:
                total_noise = 0
                for entity_type, stats in proxies['class_wise_stats'].items():
                    if 'mean' in stats:
                        original_mean = np.array(stats['mean'])
                        noisy_mean = self.add_noise(original_mean, clip_norm=clip_norm)
                        stats['mean'] = noisy_mean.tolist()
                        
                        noise_mag = np.linalg.norm(noisy_mean - original_mean)
                        total_noise += noise_mag
                        print(f"   • {entity_type:15} mean noise: {noise_mag:.6f}")
                
                print(f"   • Total noise injected: {total_noise:.6f}")
        
        # Add DP metadata
        protected_data['differential_privacy'] = {
            'enabled': True,
            'epsilon': self.epsilon,
            'delta': self.delta,
            'sigma': self.sigma,
            'clip_norm': clip_norm,
            'mechanism': 'Gaussian'
        }
        
        print("✅ Differential Privacy applied")
        
        return protected_data


def apply_dp_to_federated_results(
    input_path='outputs/federated_aggregated_results.json',
    output_path='outputs/federated_aggregated_results_dp.json',
    epsilon=1.0,
    delta=1e-5,
    clip_norm=10.0
):
    """
    Apply DP to existing federated aggregation results
    
    Args:
        input_path: Path to original aggregation results
        output_path: Path to save DP-protected results
        epsilon: Privacy budget (recommend: 0.5-2.0)
            - 0.1: Very strong privacy (high noise)
            - 1.0: Moderate privacy (balanced)
            - 5.0: Weak privacy (low noise)
        delta: Failure probability
        clip_norm: Gradient clipping threshold
    
    Returns:
        Protected data
    """
    print("=" * 80)
    print("🔒 DIFFERENTIAL PRIVACY APPLICATION")
    print("=" * 80)
    print()
    
    # Load original results
    with open(input_path, 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    # Create DP instance
    dp = DifferentialPrivacy(epsilon=epsilon, delta=delta, sensitivity=1.0)
    
    # Apply DP
    protected_data = dp.add_noise_to_aggregation(original_data, clip_norm=clip_norm)
    
    # Save protected results
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(protected_data, f, indent=2)
    
    print()
    print("=" * 80)
    print("✅ DP-PROTECTED RESULTS SAVED")
    print("=" * 80)
    print(f"\n💾 Saved to: {output_path}")
    
    print("\n📊 Privacy-Utility Tradeoff:")
    print(f"   • Epsilon (ε = {epsilon}):")
    if epsilon < 0.5:
        print("     → Very strong privacy, significant utility loss")
    elif epsilon < 2.0:
        print("     → Balanced privacy-utility tradeoff ✅")
    else:
        print("     → Weak privacy, minimal utility loss")
    
    print(f"\n🎯 Expected Impact:")
    print(f"   • Privacy Score: +0.20 to +0.35")
    print(f"   • Node Classification F1: -0.02 to -0.05")
    print(f"   • Link Prediction AUC: -0.01 to -0.03")
    print(f"   • Overall: Better privacy with acceptable utility loss")
    
    return protected_data


def compare_with_without_dp():
    """
    Compare metrics with and without DP
    """
    print("\n" + "=" * 80)
    print("📊 COMPARISON: WITH vs WITHOUT DP")
    print("=" * 80)
    
    # Load both versions
    try:
        with open('outputs/federated_aggregated_results.json', 'r') as f:
            original = json.load(f)
        
        with open('outputs/federated_aggregated_results_dp.json', 'r') as f:
            protected = json.load(f)
        
        # Compare eigenvalues
        orig_eig = np.array(original['aggregated_spectral_summary']['eigenvalues'])
        prot_eig = np.array(protected['aggregated_spectral_summary']['eigenvalues'])
        
        eig_diff = np.abs(orig_eig - prot_eig).mean()
        
        print(f"\n📊 Eigenvalues:")
        print(f"   • Mean absolute difference: {eig_diff:.6f}")
        print(f"   • Original:  {orig_eig[:3]}")
        print(f"   • Protected: {prot_eig[:3]}")
        
        # Compare structure proxies
        print(f"\n📊 Structure Proxies (sample: ORG entity):")
        if 'ORG' in original['aggregated_structure_proxies']['class_wise_stats']:
            orig_mean = np.array(original['aggregated_structure_proxies']['class_wise_stats']['ORG']['mean'])
            prot_mean = np.array(protected['aggregated_structure_proxies']['class_wise_stats']['ORG']['mean'])
            
            mean_diff = np.linalg.norm(orig_mean - prot_mean)
            
            print(f"   • L2 distance: {mean_diff:.6f}")
            print(f"   • Original mean (first 3):  {orig_mean[:3]}")
            print(f"   • Protected mean (first 3): {prot_mean[:3]}")
        
        print("\n✅ Comparison complete")
        
    except Exception as e:
        print(f"\n⚠️  Could not compare: {e}")


if __name__ == '__main__':
    """
    Main: Apply DP with different privacy levels
    """
    
    print("=" * 80)
    print("🔒 DIFFERENTIAL PRIVACY IMPROVEMENT")
    print("=" * 80)
    print("\nPrivacy Budget Options:")
    print("  • ε = 0.5  : Strong privacy (high noise)")
    print("  • ε = 1.0  : Balanced (recommended) ✅")
    print("  • ε = 2.0  : Moderate privacy")
    print("  • ε = 5.0  : Weak privacy (low noise)")
    print()
    
    # Apply DP with balanced setting
    EPSILON = 1.0  # Privacy budget (adjust based on requirements)
    DELTA = 1e-5   # Failure probability
    CLIP_NORM = 10.0  # Gradient clipping
    
    protected_data = apply_dp_to_federated_results(
        epsilon=EPSILON,
        delta=DELTA,
        clip_norm=CLIP_NORM
    )
    
    # Compare results
    compare_with_without_dp()
    
    print("\n" + "=" * 80)
    print("🎓 NEXT STEPS:")
    print("=" * 80)
    print("""
1. Re-run evaluation with DP-protected results:
   python phase4_evaluation.py --input outputs/federated_aggregated_results_dp.json

2. Measure privacy improvement:
   - Re-run membership inference attack
   - Compare attack accuracy (expect: 70% → 50-60%)

3. Tune epsilon if needed:
   - Too much utility loss? Increase ε (e.g., 2.0)
   - Need more privacy? Decrease ε (e.g., 0.5)

4. Combine with Secure Aggregation for production deployment
    """)
    
    print("=" * 80)
    print("✅ DIFFERENTIAL PRIVACY IMPROVEMENT COMPLETE")
    print("=" * 80)
