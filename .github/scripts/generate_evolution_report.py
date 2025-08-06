#!/usr/bin/env python3
"""
Generate detailed evolution report for Living-LLM system changes.
"""

import os
import json
import yaml
from pathlib import Path
from datetime import datetime
import git
import sys

def load_evolution_state():
    """Load current evolution state."""
    state_file = Path(".github/evolution_state.json")
    if not state_file.exists():
        return {}
    
    with open(state_file, 'r') as f:
        return json.load(f)

def get_git_diff_summary():
    """Get summary of git changes."""
    try:
        repo = git.Repo('.')
        
        # Get uncommitted changes
        changed_files = []
        for item in repo.index.diff(None):
            changed_files.append(f"Modified: {item.a_path}")
        
        for item in repo.untracked_files:
            changed_files.append(f"Added: {item}")
        
        return changed_files
    except Exception as e:
        print(f"Error getting git diff: {e}")
        return []

def generate_architecture_diff():
    """Generate architecture difference report."""
    state = load_evolution_state()
    evolution_data = state.get('evolution', {})
    
    if not evolution_data:
        return "No evolution data available."
    
    best_config = evolution_data.get('best_config', {})
    generation = evolution_data.get('generation', 0)
    best_fitness = evolution_data.get('best_fitness', 0.0)
    
    report = []
    report.append(f"**Generation:** {generation}")
    report.append(f"**Best Fitness:** {best_fitness:.6f}")
    report.append("")
    report.append("**Architecture Configuration:**")
    
    key_params = [
        'num_hidden_layers',
        'hidden_size', 
        'num_attention_heads',
        'intermediate_size',
        'max_position_embeddings'
    ]
    
    for param in key_params:
        if param in best_config:
            report.append(f"- {param}: {best_config[param]}")
    
    return "\n".join(report)

def generate_performance_report():
    """Generate performance improvement report."""
    state = load_evolution_state()
    training_data = state.get('training', {})
    
    if not training_data:
        return "No training data available."
    
    report = []
    report.append("**Training Performance:**")
    
    if 'latest_loss' in training_data and training_data['latest_loss']:
        report.append(f"- Latest Loss: {training_data['latest_loss']:.6f}")
    
    if 'best_loss' in training_data and training_data['best_loss']:
        report.append(f"- Best Loss: {training_data['best_loss']:.6f}")
    
    if 'total_steps' in training_data:
        report.append(f"- Total Steps: {training_data['total_steps']:,}")
    
    return "\n".join(report)

def generate_web_learning_report():
    """Generate web learning activity report."""
    # Check for recent web learning logs
    web_logs_dir = Path("logs/web_scraping")
    if not web_logs_dir.exists():
        return "No web learning data available."
    
    report = []
    report.append("**Web Learning Activity:**")
    
    # Count recent scraped content
    try:
        import sqlite3
        db_path = "web_learning.db"
        
        if os.path.exists(db_path):
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            # Count total scraped content
            cursor.execute("SELECT COUNT(*) FROM scraped_content")
            total_content = cursor.fetchone()[0]
            
            # Count recent content (last 24 hours)
            cursor.execute("""
                SELECT COUNT(*) FROM scraped_content 
                WHERE datetime(timestamp) > datetime('now', '-1 day')
            """)
            recent_content = cursor.fetchone()[0]
            
            # Average quality score
            cursor.execute("SELECT AVG(quality_score) FROM scraped_content")
            avg_quality = cursor.fetchone()[0] or 0.0
            
            report.append(f"- Total Scraped Articles: {total_content:,}")
            report.append(f"- Recent Articles (24h): {recent_content:,}")
            report.append(f"- Average Quality Score: {avg_quality:.3f}")
            
            conn.close()
        else:
            report.append("- Database not found")
            
    except Exception as e:
        report.append(f"- Error accessing database: {e}")
    
    return "\n".join(report)

def generate_system_metrics():
    """Generate system performance metrics."""
    report = []
    report.append("**System Metrics:**")
    
    # Check GPU usage if available
    try:
        import GPUtil
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu = gpus[0]
            report.append(f"- GPU Utilization: {gpu.load * 100:.1f}%")
            report.append(f"- GPU Memory: {gpu.memoryUtil * 100:.1f}%")
    except ImportError:
        report.append("- GPU metrics not available")
    
    # Check disk usage
    try:
        import shutil
        total, used, free = shutil.disk_usage('.')
        usage_percent = (used / total) * 100
        report.append(f"- Disk Usage: {usage_percent:.1f}%")
    except Exception:
        pass
    
    # Model size estimation
    state = load_evolution_state()
    evolution_data = state.get('evolution', {})
    best_config = evolution_data.get('best_config', {})
    
    if best_config:
        # Estimate parameters
        vocab_size = best_config.get('vocab_size', 50432)
        hidden_size = best_config.get('hidden_size', 2048)
        num_layers = best_config.get('num_hidden_layers', 24)
        intermediate_size = best_config.get('intermediate_size', 8192)
        
        # Rough parameter calculation
        embed_params = vocab_size * hidden_size
        layer_params = (4 * hidden_size * hidden_size + 2 * hidden_size * intermediate_size + 2 * hidden_size)
        total_params = embed_params + num_layers * layer_params
        
        report.append(f"- Estimated Parameters: {total_params:,}")
        report.append(f"- Model Size (FP32): {total_params * 4 / (1024**2):.1f} MB")
    
    return "\n".join(report)

def generate_change_highlights():
    """Generate highlights of key changes."""
    git_changes = get_git_diff_summary()
    
    if not git_changes:
        return "No file changes detected."
    
    highlights = []
    
    # Categorize changes
    core_changes = [f for f in git_changes if 'src/core/' in f]
    evolution_changes = [f for f in git_changes if 'src/evolution/' in f]
    web_changes = [f for f in git_changes if 'src/web_learning/' in f]
    config_changes = [f for f in git_changes if 'configs/' in f]
    
    if core_changes:
        highlights.append("🧠 **Core Model Changes:**")
        for change in core_changes[:5]:  # Limit to 5
            highlights.append(f"  - {change}")
        if len(core_changes) > 5:
            highlights.append(f"  - ... and {len(core_changes) - 5} more")
        highlights.append("")
    
    if evolution_changes:
        highlights.append("🧬 **Evolution System Changes:**")
        for change in evolution_changes[:3]:
            highlights.append(f"  - {change}")
        highlights.append("")
    
    if web_changes:
        highlights.append("🌐 **Web Learning Changes:**")
        for change in web_changes[:3]:
            highlights.append(f"  - {change}")
        highlights.append("")
    
    if config_changes:
        highlights.append("⚙️ **Configuration Changes:**")
        for change in config_changes[:3]:
            highlights.append(f"  - {change}")
    
    return "\n".join(highlights)

def main():
    """Generate complete evolution report."""
    print("📊 Generating Living-LLM evolution report...")
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    
    report_parts = []
    
    # Header
    report_parts.append("# 🧬 Living-LLM Evolution Report")
    report_parts.append("")
    report_parts.append(f"**Generated:** {timestamp}")
    report_parts.append("**Status:** Automatic Evolution Update")
    report_parts.append("")
    
    # Evolution summary
    report_parts.append("## 📈 Evolution Summary")
    report_parts.append("")
    report_parts.append(generate_architecture_diff())
    report_parts.append("")
    
    # Performance report
    report_parts.append("## 🎯 Performance Metrics")
    report_parts.append("")
    report_parts.append(generate_performance_report())
    report_parts.append("")
    
    # Web learning report
    report_parts.append("## 🌐 Web Learning Status")
    report_parts.append("")
    report_parts.append(generate_web_learning_report())
    report_parts.append("")
    
    # System metrics
    report_parts.append("## 💻 System Metrics")
    report_parts.append("")
    report_parts.append(generate_system_metrics())
    report_parts.append("")
    
    # Change highlights
    report_parts.append("## 🔄 Recent Changes")
    report_parts.append("")
    report_parts.append(generate_change_highlights())
    report_parts.append("")
    
    # Footer
    report_parts.append("---")
    report_parts.append("*This report was automatically generated by the Living-LLM evolution system.*")
    report_parts.append("")
    report_parts.append("**Next Evolution Check:** In 1 hour")
    report_parts.append("")
    report_parts.append("🤖 **Living-LLM**: Continuously evolving AI architecture")
    
    # Save report
    full_report = "\n".join(report_parts)
    
    with open("evolution_report.md", "w") as f:
        f.write(full_report)
    
    print("✅ Evolution report generated successfully!")
    print(f"📄 Report saved to: evolution_report.md")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())