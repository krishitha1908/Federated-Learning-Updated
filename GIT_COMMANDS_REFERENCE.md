# Git Commands Reference
## Quick Guide for Push/Pull Operations

---

## 🔽 **PULL** (Download latest code from GitHub)

### Basic Pull
```bash
# Pull latest changes from GitHub
git pull origin main
```

### What it does:
1. Downloads (fetch) new commits from GitHub
2. Merges them into your local code
3. Updates your files

### When to use:
- Before starting new work
- After someone else pushes to GitHub
- To sync your local code with remote

---

## 🔼 **PUSH** (Upload your code to GitHub)

### Basic Push
```bash
# Push your commits to GitHub
git push origin main
```

### What it does:
1. Uploads your local commits to GitHub
2. Updates the remote repository
3. Makes your changes visible to others

### When to use:
- After committing your changes
- When you want to backup your work
- When sharing with collaborators

---

## 📦 **Complete Workflow: Make Changes → Push**

### Step-by-Step Example:

```bash
# 1. Check current status
git status

# 2. Add specific files to staging
git add file1.py file2.py

# OR add all changed files
git add .

# 3. Commit with a message
git commit -m "Your descriptive message here"

# 4. Push to GitHub
git push origin main
```

---

## 🔍 **Checking Status**

### See what's changed
```bash
# See modified, added, deleted files
git status

# See commit history
git log --oneline -5

# See what's different from remote
git fetch origin
git status
```

---

## ⚠️ **Common Scenarios**

### Scenario 1: You want to push but someone else pushed first

```bash
# Error: "Updates were rejected because the remote contains work..."

# Solution:
git pull origin main          # Pull their changes first
# (Resolve any conflicts if needed)
git push origin main          # Now push your changes
```

### Scenario 2: You want to see what changed before pulling

```bash
# Fetch changes without merging
git fetch origin

# See what's new
git log HEAD..origin/main --oneline

# Pull if you like what you see
git pull origin main
```

### Scenario 3: You modified files and want to discard changes

```bash
# Discard changes to specific file
git checkout -- filename.py

# Discard all changes (CAREFUL!)
git reset --hard HEAD
```

### Scenario 4: You want to undo last commit (but keep changes)

```bash
# Undo commit, keep changes in working directory
git reset --soft HEAD~1

# Undo commit and changes (CAREFUL!)
git reset --hard HEAD~1
```

---

## 🎯 **Most Common Commands (90% of time)**

```bash
# Check status
git status

# Add all changes
git add .

# Commit
git commit -m "Description of changes"

# Push
git push origin main

# Pull
git pull origin main

# See recent commits
git log --oneline -10
```

---

## 🔧 **Useful Variations**

### Push with upstream tracking (first time)
```bash
git push -u origin main
# After this, you can just use: git push
```

### Pull with rebase (cleaner history)
```bash
git pull --rebase origin main
```

### Add and commit in one step
```bash
git commit -am "Message here"
# Only works for MODIFIED files, not new files
```

### See detailed changes
```bash
# See what changed in files
git diff

# See what's staged for commit
git diff --staged
```

---

## 📚 **Your Project-Specific Workflow**

Based on your project structure:

### After making code changes:
```bash
cd ~/network_fault_fl

# Check what changed
git status

# Add new/modified files
git add preprocessing/pipeline.py demo_privacy_focus.py docs/PPT_SLIDES_CONTENT.md

# Commit with descriptive message
git commit -m "Add privacy-focused demo and PPT slide content"

# Push to GitHub
git push origin main
```

### Before starting work:
```bash
cd ~/network_fault_fl

# Get latest code
git pull origin main

# Verify you're up to date
git status
# Should say: "Your branch is up to date with 'origin/main'"
```

---

## 🚨 **Important Notes**

### DO:
✅ Commit often with clear messages
✅ Pull before starting new work
✅ Push at end of day to backup
✅ Use descriptive commit messages

### DON'T:
❌ Force push (git push -f) unless you know what you're doing
❌ Commit sensitive data (passwords, API keys)
❌ Push broken code (test first!)
❌ Make vague commit messages ("fixed stuff")

---

## 🎓 **Good Commit Message Examples**

### Good:
```bash
git commit -m "Fix pandas inplace warning in preprocessing pipeline"
git commit -m "Add privacy-utility tradeoff analysis script"
git commit -m "Update PPT slides to focus on federated learning"
```

### Bad:
```bash
git commit -m "fix"
git commit -m "stuff"
git commit -m "asdfasdf"
git commit -m "final version" (there's always another final version!)
```

---

## 🔄 **Complete Pull-Push Cycle**

```bash
# Morning: Start work
git pull origin main

# ... make changes to files ...

# Afternoon: Save progress
git status                           # See what changed
git add .                            # Stage all changes
git commit -m "Work in progress"     # Commit locally
git push origin main                 # Backup to GitHub

# ... continue working ...

# Evening: Final push
git add .
git commit -m "Complete feature X"
git push origin main
```

---

## 🆘 **Emergency Commands**

### "I messed up everything!"
```bash
# Discard ALL local changes and reset to GitHub version
git fetch origin
git reset --hard origin/main
# ⚠️ WARNING: This deletes all uncommitted changes!
```

### "I committed sensitive data!"
```bash
# If you haven't pushed yet:
git reset --soft HEAD~1        # Undo commit
# Edit files to remove sensitive data
git add .
git commit -m "Fixed version"

# If you already pushed:
# Contact GitHub support or use git-filter-branch (complex)
```

### "Git says I have merge conflicts!"
```bash
# 1. Open the conflicted files
# 2. Look for markers like <<<<<<< HEAD
# 3. Edit to keep what you want
# 4. Remove the markers
# 5. Then:
git add conflicted_file.py
git commit -m "Resolved merge conflict"
git push origin main
```

---

## 📖 **Learn More**

### Official Git Documentation:
https://git-scm.com/docs

### Interactive Git Tutorial:
https://learngitbranching.js.org/

### Quick Reference:
https://training.github.com/downloads/github-git-cheat-sheet.pdf

---

## 💡 **Pro Tips**

1. **Commit messages should complete this sentence:**
   "If applied, this commit will _______"
   
   Good: "If applied, this commit will *fix pandas inplace warning*"
   Bad: "If applied, this commit will *stuff*"

2. **Pull before push:**
   Always pull before pushing to avoid conflicts

3. **Check status frequently:**
   `git status` is your friend - use it often!

4. **Test before pushing:**
   Make sure code runs before pushing to GitHub

5. **Use .gitignore:**
   Already set up in your project to ignore venv/, __pycache__/, etc.

---

## 🎯 **Your Current Situation**

As of now:
- Repository: https://github.com/krishitha1908/Federated-Learning-for-Network-Fault-Detection.git
- Branch: main
- Latest commit: 36fd967 (Phase 4: Graph Neural Networks)
- Status: ✅ Up to date

**Ready to work!** 🚀
