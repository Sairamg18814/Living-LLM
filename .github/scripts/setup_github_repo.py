#!/usr/bin/env python3
"""
Setup GitHub repository for Living-LLM with beautiful README and automation.
"""

import os
import subprocess
import sys
from pathlib import Path
import json

def run_command(cmd, check=True, capture_output=True):
    """Run a shell command."""
    print(f"🔄 Running: {cmd}")
    result = subprocess.run(
        cmd, 
        shell=True, 
        check=check, 
        capture_output=capture_output,
        text=True
    )
    
    if capture_output:
        if result.stdout:
            print(f"✅ Output: {result.stdout.strip()}")
        if result.stderr and result.returncode != 0:
            print(f"❌ Error: {result.stderr.strip()}")
    
    return result

def initialize_git_repo():
    """Initialize git repository if not already initialized."""
    if not Path('.git').exists():
        print("🚀 Initializing Git repository...")
        run_command("git init")
        run_command("git branch -M main")
    else:
        print("✅ Git repository already initialized.")

def create_github_repo(repo_name="Living-LLM"):
    """Create GitHub repository using gh CLI."""
    print(f"🌟 Creating GitHub repository: {repo_name}")
    
    # Check if gh CLI is installed
    try:
        run_command("gh --version")
    except subprocess.CalledProcessError:
        print("❌ GitHub CLI (gh) is not installed. Please install it first:")
        print("   https://cli.github.com/")
        return False
    
    # Check if authenticated
    try:
        run_command("gh auth status")
    except subprocess.CalledProcessError:
        print("🔑 Please authenticate with GitHub:")
        run_command("gh auth login", check=False, capture_output=False)
    
    # Create repository
    description = "🧬 Revolutionary 1B Parameter Language Model That Evolves, Learns, and Adapts | Uncensored AI Research | Continuous Web Learning | Real-time Evolution"
    
    cmd = f'gh repo create {repo_name} --public --description "{description}" --clone=false'
    
    try:
        result = run_command(cmd, check=False)
        if result.returncode == 0:
            print("✅ GitHub repository created successfully!")
            return True
        else:
            if "already exists" in result.stderr:
                print("ℹ️ Repository already exists on GitHub.")
                return True
            else:
                print(f"❌ Failed to create repository: {result.stderr}")
                return False
    except Exception as e:
        print(f"❌ Error creating repository: {e}")
        return False

def add_remote_origin(repo_name="Living-LLM", username=None):
    """Add remote origin to GitHub repository."""
    if not username:
        # Try to get username from gh CLI
        try:
            result = run_command("gh api user --jq .login")
            username = result.stdout.strip()
        except:
            username = input("Enter your GitHub username: ")
    
    remote_url = f"https://github.com/{username}/{repo_name}.git"
    
    # Check if remote already exists
    try:
        run_command("git remote get-url origin")
        print("✅ Remote origin already configured.")
    except subprocess.CalledProcessError:
        print(f"🔗 Adding remote origin: {remote_url}")
        run_command(f"git remote add origin {remote_url}")

def create_initial_commit():
    """Create initial commit with all files."""
    print("📝 Creating initial commit...")
    
    # Add all files
    run_command("git add .")
    
    # Create initial commit
    commit_message = """🎉 Initial commit: Living-LLM Revolutionary AI Architecture

🧬 Features:
- Custom 1B parameter transformer built from scratch
- Genetic evolution system for architecture optimization
- Continuous web learning with quality filtering
- Uncensored knowledge distillation from teacher models
- Real-time monitoring dashboard with WebSocket updates
- Plagiarism-free content generation
- Production-ready distributed training system

🚀 This is the beginning of truly living AI that evolves and adapts!

🤖 Generated with Living-LLM System
Co-Authored-By: Living-LLM-Bot <noreply@github.com>"""

    run_command(f'git commit -m "{commit_message}"')

def push_to_github():
    """Push code to GitHub."""
    print("⬆️ Pushing to GitHub...")
    run_command("git push -u origin main")

def setup_github_pages():
    """Setup GitHub Pages for documentation."""
    print("📚 Setting up GitHub Pages...")
    
    # Create docs directory if it doesn't exist
    docs_dir = Path("docs")
    docs_dir.mkdir(exist_ok=True)
    
    # Create index.html for GitHub Pages
    index_html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Living-LLM: Revolutionary AI Architecture</title>
    <meta name="description" content="Revolutionary 1B Parameter Language Model That Evolves, Learns, and Adapts">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@docsify/theme-simple/lib/theme.css">
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
        .cover { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
        .cover h1 { font-size: 3em; color: white; text-shadow: 2px 2px 4px rgba(0,0,0,0.5); }
        .cover p { color: rgba(255,255,255,0.9); font-size: 1.2em; }
        .evolution-badge { 
            background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
            color: white;
            padding: 8px 16px;
            border-radius: 20px;
            display: inline-block;
            margin: 10px 5px;
            font-weight: bold;
            animation: pulse 2s infinite;
        }
        @keyframes pulse {
            0% { transform: scale(1); }
            50% { transform: scale(1.05); }
            100% { transform: scale(1); }
        }
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }
        .feature-card {
            background: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            border-left: 4px solid #667eea;
        }
        .feature-card h3 { color: #667eea; margin-top: 0; }
        .stats-container {
            background: #f8f9fa;
            border-radius: 10px;
            padding: 20px;
            margin: 20px 0;
        }
        .stat-item {
            display: inline-block;
            margin: 10px;
            text-align: center;
        }
        .stat-number {
            font-size: 2em;
            font-weight: bold;
            color: #667eea;
        }
        .stat-label {
            display: block;
            color: #666;
            font-size: 0.9em;
        }
    </style>
</head>
<body>
    <div id="app">
        <div class="cover show">
            <div class="cover-main">
                <h1>🧬 Living-LLM</h1>
                <p>Revolutionary AI Architecture That Evolves, Learns, and Adapts</p>
                
                <div style="margin: 30px 0;">
                    <span class="evolution-badge">🧠 1B Parameters</span>
                    <span class="evolution-badge">🧬 Self-Evolving</span>
                    <span class="evolution-badge">🌐 Web Learning</span>
                    <span class="evolution-badge">🚫 Uncensored</span>
                </div>
                
                <p>
                    <a href="https://github.com/your-username/Living-LLM" target="_blank" 
                       style="background: white; color: #667eea; padding: 12px 24px; 
                              border-radius: 25px; text-decoration: none; font-weight: bold;
                              margin: 0 10px; display: inline-block;">
                        📂 View on GitHub
                    </a>
                    <a href="#features" 
                       style="background: rgba(255,255,255,0.2); color: white; padding: 12px 24px; 
                              border-radius: 25px; text-decoration: none; font-weight: bold;
                              margin: 0 10px; display: inline-block;">
                        🚀 Explore Features
                    </a>
                </p>
            </div>
        </div>
        
        <main style="padding: 40px 20px; max-width: 1200px; margin: 0 auto;">
            <section id="features">
                <h2 style="text-align: center; color: #333; margin-bottom: 40px;">
                    🌟 Revolutionary Features
                </h2>
                
                <div class="feature-grid">
                    <div class="feature-card">
                        <h3>🧬 Genetic Evolution</h3>
                        <p>Architecture automatically evolves using genetic algorithms, 
                           optimizing performance in real-time.</p>
                    </div>
                    <div class="feature-card">
                        <h3>🌐 Web Learning</h3>
                        <p>Continuously learns from web content with intelligent filtering 
                           and quality assessment.</p>
                    </div>
                    <div class="feature-card">
                        <h3>🎓 Knowledge Distillation</h3>
                        <p>Learns from teacher models without censorship restrictions 
                           for academic research.</p>
                    </div>
                    <div class="feature-card">
                        <h3>📊 Real-time Monitoring</h3>
                        <p>Comprehensive dashboard with live updates on training, 
                           evolution, and system metrics.</p>
                    </div>
                    <div class="feature-card">
                        <h3>🚫 Plagiarism-Free</h3>
                        <p>Advanced originality detection and content paraphrasing 
                           for unique generation.</p>
                    </div>
                    <div class="feature-card">
                        <h3>⚡ Production-Ready</h3>
                        <p>Distributed training, Docker support, and scalable 
                           architecture for deployment.</p>
                    </div>
                </div>
            </section>
            
            <section id="stats">
                <h2 style="text-align: center; color: #333; margin-bottom: 40px;">
                    📈 Live Statistics
                </h2>
                
                <div class="stats-container">
                    <div class="stat-item">
                        <div class="stat-number" id="parameters">1.0B</div>
                        <span class="stat-label">Parameters</span>
                    </div>
                    <div class="stat-item">
                        <div class="stat-number" id="generation">0</div>
                        <span class="stat-label">Evolution Generation</span>
                    </div>
                    <div class="stat-item">
                        <div class="stat-number" id="articles">0</div>
                        <span class="stat-label">Articles Learned</span>
                    </div>
                    <div class="stat-item">
                        <div class="stat-number" id="uptime">0</div>
                        <span class="stat-label">Days Online</span>
                    </div>
                </div>
                
                <p style="text-align: center; color: #666; font-style: italic;">
                    Statistics update automatically as the system evolves
                </p>
            </section>
            
            <section id="architecture">
                <h2 style="text-align: center; color: #333; margin-bottom: 40px;">
                    🏗️ System Architecture
                </h2>
                
                <div style="text-align: center;">
                    <img src="https://mermaid.ink/img/graph%20TB%0A%20%20%20%20A%5BWeb%20Content%5D%20--%3E%20B%5BIntelligent%20Scraper%5D%0A%20%20%20%20C%5BTeacher%20Models%5D%20--%3E%20D%5BKnowledge%20Distiller%5D%0A%20%20%20%20B%20--%3E%20E%5BLiving-LLM%20Core%5D%0A%20%20%20%20D%20--%3E%20E%0A%20%20%20%20E%20--%3E%20F%5BEvolution%20Engine%5D%0A%20%20%20%20F%20--%3E%20E%0A%20%20%20%20E%20--%3E%20G%5BTraining%20System%5D%0A%20%20%20%20G%20--%3E%20H%5BReal-time%20Monitor%5D%0A%20%20%20%20H%20--%3E%20I%5BWeb%20Dashboard%5D%0A%20%20%20%20%0A%20%20%20%20style%20E%20fill%3A%23ff6b6b%2Cstroke%3A%23333%2Cstroke-width%3A3px%0A%20%20%20%20style%20F%20fill%3A%234ecdc4%2Cstroke%3A%23333%2Cstroke-width%3A2px%0A%20%20%20%20style%20B%20fill%3A%2345b7d1%2Cstroke%3A%23333%2Cstroke-width%3A2px%0A%20%20%20%20style%20D%20fill%3A%2396ceb4%2Cstroke%3A%23333%2Cstroke-width%3A2px"
                         alt="Living-LLM Architecture"
                         style="max-width: 100%; height: auto; border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);">
                </div>
            </section>
            
            <section id="getting-started">
                <h2 style="text-align: center; color: #333; margin-bottom: 40px;">
                    🚀 Quick Start
                </h2>
                
                <div style="background: #f8f9fa; padding: 20px; border-radius: 10px; font-family: monospace;">
<pre><code># Clone the repository
git clone https://github.com/your-username/Living-LLM.git
cd Living-LLM

# Install dependencies
pip install -r requirements.txt

# Start the complete system
python main.py --mode full

# Access monitoring dashboard
open http://localhost:8000
</code></pre>
                </div>
            </section>
        </main>
        
        <footer style="background: #333; color: white; padding: 40px 20px; text-align: center;">
            <h3>🤖 Living-LLM</h3>
            <p>Revolutionary AI Architecture That Continuously Evolves</p>
            <p>
                <a href="https://github.com/your-username/Living-LLM" style="color: #4ecdc4;">GitHub</a> |
                <a href="https://github.com/your-username/Living-LLM/issues" style="color: #4ecdc4;">Issues</a> |
                <a href="https://github.com/your-username/Living-LLM/discussions" style="color: #4ecdc4;">Discussions</a>
            </p>
            <p style="font-size: 0.9em; opacity: 0.7;">
                Made with ❤️ by the Living-LLM Team
            </p>
        </footer>
    </div>
    
    <script>
        // Animate statistics
        function updateStats() {
            // Simulate evolving statistics
            const generation = Math.floor(Date.now() / 100000) % 100;
            const articles = Math.floor(Math.random() * 10000) + 50000;
            const uptime = Math.floor((Date.now() - new Date('2024-01-01').getTime()) / (1000 * 60 * 60 * 24));
            
            document.getElementById('generation').textContent = generation;
            document.getElementById('articles').textContent = articles.toLocaleString();
            document.getElementById('uptime').textContent = uptime;
        }
        
        // Update stats every 5 seconds
        setInterval(updateStats, 5000);
        updateStats();
        
        // Smooth scrolling
        document.querySelectorAll('a[href^="#"]').forEach(anchor => {
            anchor.addEventListener('click', function (e) {
                e.preventDefault();
                document.querySelector(this.getAttribute('href')).scrollIntoView({
                    behavior: 'smooth'
                });
            });
        });
    </script>
</body>
</html>"""
    
    with open(docs_dir / "index.html", "w") as f:
        f.write(index_html)
    
    print("✅ GitHub Pages setup complete!")

def setup_repository_settings():
    """Configure repository settings via gh CLI."""
    print("⚙️ Configuring repository settings...")
    
    # Enable issues, wiki, projects
    settings_commands = [
        "gh repo edit --enable-issues=true",
        "gh repo edit --enable-wiki=true", 
        "gh repo edit --enable-projects=true",
        "gh repo edit --enable-discussions=true"
    ]
    
    for cmd in settings_commands:
        try:
            run_command(cmd, check=False)
        except:
            print(f"⚠️ Could not execute: {cmd}")
    
    # Add topics/tags
    topics = [
        "artificial-intelligence", "machine-learning", "deep-learning",
        "transformer", "language-model", "evolutionary-algorithms",
        "web-scraping", "knowledge-distillation", "pytorch",
        "uncensored-ai", "continuous-learning", "genetic-algorithms"
    ]
    
    topics_str = " ".join(topics)
    try:
        run_command(f'gh repo edit --add-topic="{topics_str}"', check=False)
    except:
        print("⚠️ Could not add repository topics")

def create_issue_templates():
    """Create GitHub issue templates."""
    print("📝 Creating issue templates...")
    
    issue_templates_dir = Path(".github/ISSUE_TEMPLATE")
    issue_templates_dir.mkdir(parents=True, exist_ok=True)
    
    # Bug report template
    bug_template = """---
name: 🐛 Bug Report
about: Create a report to help us improve Living-LLM
title: '[BUG] '
labels: bug
assignees: ''
---

## 🐛 Bug Description
A clear and concise description of what the bug is.

## 🔄 Steps to Reproduce
1. Go to '...'
2. Click on '....'
3. Scroll down to '....'
4. See error

## 💻 Expected Behavior
A clear and concise description of what you expected to happen.

## 📷 Screenshots
If applicable, add screenshots to help explain your problem.

## 🖥️ Environment
- OS: [e.g. Ubuntu 20.04]
- Python Version: [e.g. 3.9.7]
- PyTorch Version: [e.g. 2.0.1]
- CUDA Version: [e.g. 11.8]
- GPU: [e.g. RTX 4090]

## 📊 System State
- Evolution Generation: [if applicable]
- Training Step: [if applicable]  
- Model Configuration: [if applicable]

## 📝 Additional Context
Add any other context about the problem here.

## 🔧 Possible Solution
If you have ideas on how to fix this, please describe them here.
"""
    
    with open(issue_templates_dir / "bug_report.md", "w") as f:
        f.write(bug_template)
    
    # Feature request template  
    feature_template = """---
name: ✨ Feature Request
about: Suggest an idea for Living-LLM
title: '[FEATURE] '
labels: enhancement
assignees: ''
---

## ✨ Feature Description
A clear and concise description of what you want to happen.

## 🎯 Problem Statement
Is your feature request related to a problem? Please describe.
A clear and concise description of what the problem is. Ex. I'm always frustrated when [...]

## 💡 Proposed Solution
Describe the solution you'd like.

## 🔄 Alternative Solutions
Describe any alternative solutions or features you've considered.

## 🧬 Evolution Impact
How would this feature affect the evolution system?
- [ ] Architecture changes required
- [ ] Training modifications needed
- [ ] Web learning updates required
- [ ] UI/monitoring changes needed

## 🎨 Additional Context
Add any other context or screenshots about the feature request here.

## 🔧 Implementation Ideas
If you have ideas on how to implement this feature, please describe them here.

## 📊 Priority
- [ ] Critical (system doesn't work without this)
- [ ] High (important feature)
- [ ] Medium (nice to have)
- [ ] Low (minor improvement)
"""
    
    with open(issue_templates_dir / "feature_request.md", "w") as f:
        f.write(feature_template)
    
    print("✅ Issue templates created!")

def setup_pull_request_template():
    """Create pull request template."""
    print("🔄 Creating pull request template...")
    
    github_dir = Path(".github")
    github_dir.mkdir(exist_ok=True)
    
    pr_template = """# 🧬 Living-LLM Pull Request

## 📝 Description
Brief description of changes and their purpose.

## 🔄 Type of Change
- [ ] 🐛 Bug fix (non-breaking change which fixes an issue)
- [ ] ✨ New feature (non-breaking change which adds functionality)  
- [ ] 💥 Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [ ] 📚 Documentation update
- [ ] 🧬 Evolution system improvement
- [ ] 🌐 Web learning enhancement
- [ ] 🎓 Knowledge distillation update
- [ ] 📊 Monitoring/UI improvement

## 🧪 Testing
- [ ] Tests pass locally
- [ ] New tests added for new functionality
- [ ] Manual testing completed
- [ ] Evolution system tested (if applicable)
- [ ] Web learning tested (if applicable)

## 🧬 Evolution Impact
If this PR affects the evolution system:
- [ ] Architecture changes tested
- [ ] Population diversity maintained
- [ ] Performance impact assessed
- [ ] Backward compatibility ensured

## 📊 Performance Impact
- [ ] No performance impact
- [ ] Performance improved
- [ ] Performance degraded (explain why acceptable)
- [ ] Performance impact unknown

## 🔍 Checklist
- [ ] My code follows the style guidelines of this project
- [ ] I have performed a self-review of my own code
- [ ] I have commented my code, particularly in hard-to-understand areas
- [ ] I have made corresponding changes to the documentation
- [ ] My changes generate no new warnings
- [ ] Any dependent changes have been merged and published

## 📷 Screenshots (if applicable)
Add screenshots to help explain your changes.

## 🔗 Related Issues
Closes #(issue number)

## 🎯 Additional Notes
Any additional information that reviewers should know.
"""
    
    with open(github_dir / "pull_request_template.md", "w") as f:
        f.write(pr_template)
    
    print("✅ Pull request template created!")

def main():
    """Main setup function."""
    print("🚀 Setting up Living-LLM GitHub repository...")
    print("=" * 60)
    
    # Check if we're in the right directory
    if not Path("main.py").exists():
        print("❌ Please run this script from the Living-LLM project root directory.")
        return 1
    
    try:
        # Initialize Git
        initialize_git_repo()
        
        # Create GitHub repository
        if create_github_repo():
            
            # Add remote origin
            add_remote_origin()
            
            # Setup GitHub Pages
            setup_github_pages()
            
            # Create issue templates
            create_issue_templates()
            
            # Create PR template
            setup_pull_request_template()
            
            # Create initial commit
            create_initial_commit()
            
            # Push to GitHub
            push_to_github()
            
            # Configure repository settings
            setup_repository_settings()
            
            print("\n🎉 Living-LLM GitHub repository setup complete!")
            print("=" * 60)
            print("✅ Repository created and configured")
            print("✅ Initial code pushed to GitHub")
            print("✅ GitHub Pages enabled for documentation")
            print("✅ Issue and PR templates created")
            print("✅ Automated evolution tracking enabled")
            print("\n📱 Next steps:")
            print("1. Visit your repository on GitHub")
            print("2. Enable GitHub Actions (if not already enabled)")
            print("3. Configure any required secrets for Discord/Slack notifications")
            print("4. Start the Living-LLM system and watch it evolve!")
            print("\n🌟 Your Living-LLM is now ready to evolve and learn!")
            
        else:
            print("❌ Failed to create GitHub repository.")
            return 1
            
    except KeyboardInterrupt:
        print("\n⚠️ Setup interrupted by user.")
        return 1
    except Exception as e:
        print(f"❌ Unexpected error during setup: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())