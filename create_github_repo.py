#!/usr/bin/env python3
"""
create_github_repo.py
─────────────────────
Creates a GitHub repository named "documind" and pushes the code.

Usage:
    python create_github_repo.py --token YOUR_GITHUB_TOKEN

Get a GitHub Personal Access Token:
  1. Go to https://github.com/settings/tokens
  2. Click "Generate new token (classic)"
  3. Select scopes: repo (full), workflow
  4. Copy the token

Then run:
    python create_github_repo.py --token ghp_xxxxxxxxxxxxxx
"""

import argparse
import subprocess
import sys
import urllib.request
import urllib.error
import json


def create_github_repo(token: str, repo_name: str = "documind") -> dict:
    """Create a new GitHub repository using the REST API."""
    url = "https://api.github.com/user/repos"
    payload = json.dumps({
        "name": repo_name,
        "description": "🧠 DocuMind – RAG-powered document Q&A system built with LangChain, ChromaDB, Gemini, and Streamlit",
        "private": False,
        "auto_init": False,
        "has_issues": True,
        "has_wiki": False,
    }).encode("utf-8")

    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "Content-Type": "application/json",
        "User-Agent": "DocuMind-Setup",
    }

    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")

    try:
        with urllib.request.urlopen(req) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as e:
        body = json.loads(e.read())
        if e.code == 422 and "already exists" in str(body):
            print(f"ℹ️  Repository '{repo_name}' already exists on GitHub.")
            # Get existing repo info
            get_url = f"https://api.github.com/repos/{get_username(token)}/{repo_name}"
            get_req = urllib.request.Request(get_url, headers=headers)
            with urllib.request.urlopen(get_req) as r:
                return json.loads(r.read())
        raise Exception(f"GitHub API error {e.code}: {body.get('message', e.reason)}")


def get_username(token: str) -> str:
    """Get the authenticated GitHub username."""
    url = "https://api.github.com/user"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "DocuMind-Setup",
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as response:
        return json.loads(response.read())["login"]


def run_git(args: list, cwd: str = ".") -> str:
    """Run a git command and return output."""
    result = subprocess.run(
        ["git"] + args,
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise Exception(f"git {' '.join(args)} failed:\n{result.stderr}")
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description="Create GitHub repo and push DocuMind")
    parser.add_argument("--token", required=True, help="GitHub Personal Access Token")
    parser.add_argument("--repo", default="documind", help="Repository name (default: documind)")
    args = parser.parse_args()

    token = args.token
    repo_name = args.repo

    print("🔍 Fetching your GitHub username...")
    username = get_username(token)
    print(f"   Logged in as: {username}")

    print(f"\n📦 Creating GitHub repository '{repo_name}'...")
    repo_info = create_github_repo(token, repo_name)
    remote_url = repo_info["clone_url"]
    html_url = repo_info["html_url"]
    print(f"   ✅ Repository URL: {html_url}")

    print("\n🔗 Setting git remote...")
    # Use token in URL for authentication
    auth_url = remote_url.replace("https://", f"https://{token}@")
    try:
        run_git(["remote", "remove", "origin"])
    except Exception:
        pass  # No existing remote — that is fine
    run_git(["remote", "add", "origin", auth_url])
    print("   ✅ Remote 'origin' set")

    print("\n🚀 Pushing code to GitHub...")
    run_git(["push", "-u", "origin", "main"])
    print("   ✅ Code pushed successfully!")

    print("\n" + "=" * 60)
    print("  🎉 SUCCESS! DocuMind is now on GitHub!")
    print("=" * 60)
    print(f"\n  Repository: {html_url}")
    print(f"\n  Next steps:")
    print(f"  1. Add your GOOGLE_API_KEY to .env (already gitignored)")
    print(f"  2. Activate venv: venv\\Scripts\\activate")
    print(f"  3. Test pipeline: python test_pipeline.py")
    print(f"  4. Run app:       streamlit run app.py")
    print(f"\n  To deploy on Streamlit Cloud:")
    print(f"  → https://share.streamlit.io")
    print(f"    Main file: app.py")
    print(f"    Secret: GOOGLE_API_KEY = your_key")
    print("=" * 60)


if __name__ == "__main__":
    main()
