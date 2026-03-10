"""
profile_analyzer.py — Analyze your LinkedIn profile & posts.
Gives actionable suggestions to improve headline, summary, experience, skills, etc.
"""

import json
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from openai import OpenAI

import config

console = Console()

# ─── Profile Sections to Analyze ─────────────────────────────
PROFILE_SECTIONS = [
    "headline",
    "summary",
    "experience",
    "education",
    "skills",
    "recommendations",
    "featured",
    "activity",
    "certifications",
    "volunteer",
    "profile_photo",
    "banner_image",
    "custom_url",
]


def fetch_profile_via_apify(profile_url: str) -> dict:
    """
    Scrape a LinkedIn profile using Apify's LinkedIn Profile Scraper.
    Returns raw profile data as a dictionary.
    """
    from apify_client import ApifyClient

    client = ApifyClient(config.APIFY_API_TOKEN)

    run_input = {
        "profileUrls": [profile_url],
        "proxyConfiguration": {"useApifyProxy": True},
    }

    console.print(f"[cyan]Fetching profile data for:[/cyan] {profile_url}")
    run = client.actor(config.APIFY_LINKEDIN_PROFILE_SCRAPER).call(run_input=run_input)

    items = list(client.dataset(run["defaultDatasetId"]).iterate_items())
    if not items:
        console.print("[red]No profile data returned from Apify.[/red]")
        return {}

    return items[0]


def analyze_profile_with_ai(profile_data: dict) -> str:
    """
    Send the profile data to OpenAI for a comprehensive analysis
    covering strengths, weaknesses, and improvement suggestions.
    """
    client = OpenAI(api_key=config.OPENAI_API_KEY)

    system_prompt = """You are a senior LinkedIn career coach and personal branding expert.
Analyze the given LinkedIn profile data and provide:

1. **Profile Score** (out of 100) with breakdown by section
2. **Strengths** — what's already working well
3. **Critical Improvements** — top 5 things to fix immediately
4. **Headline Suggestions** — 3 alternative headlines with reasoning
5. **Summary Rewrite** — a compelling 'About' section draft
6. **Experience Optimization** — how to improve bullet points (use metrics, action verbs)
7. **Skills & Endorsements** — missing skills to add based on target roles
8. **Content Strategy** — what kind of posts they should make
9. **Network Growth Tips** — how to grow connections strategically
10. **SEO Keywords** — keywords to weave into the profile for discoverability

Be specific, actionable, and reference actual data from the profile."""

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        temperature=config.OPENAI_TEMPERATURE,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Here is the LinkedIn profile data:\n\n{json.dumps(profile_data, indent=2, default=str)}",
            },
        ],
    )

    return response.choices[0].message.content


def analyze_recent_posts(profile_data: dict) -> str:
    """
    If the profile data includes recent activity/posts,
    analyze them for engagement patterns and improvement areas.
    """
    client = OpenAI(api_key=config.OPENAI_API_KEY)

    posts = profile_data.get("posts", profile_data.get("activity", []))
    if not posts:
        return "No recent posts found in profile data. Consider starting to post regularly!"

    system_prompt = """You are a LinkedIn content strategist.
Analyze these recent LinkedIn posts and provide:
1. **Content themes** — what topics they post about
2. **Engagement patterns** — which posts get more engagement and why
3. **Writing style assessment** — tone, length, formatting
4. **Top 5 improvement tips** for their posting strategy
5. **Content calendar suggestion** — a 2-week posting plan based on what works"""

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        temperature=config.OPENAI_TEMPERATURE,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Here are the recent LinkedIn posts:\n\n{json.dumps(posts, indent=2, default=str)}",
            },
        ],
    )

    return response.choices[0].message.content


def display_results(profile_analysis: str, post_analysis: str):
    """Pretty-print the analysis results."""
    console.print(Panel("[bold green]📊 LINKEDIN PROFILE ANALYSIS[/bold green]", expand=False))
    console.print(profile_analysis)
    console.print()
    console.print(Panel("[bold blue]📝 POST & ACTIVITY ANALYSIS[/bold blue]", expand=False))
    console.print(post_analysis)


def save_results(profile_analysis: str, post_analysis: str):
    """Save analysis to output folder."""
    import os
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(config.OUTPUT_DIR, f"profile_analysis_{timestamp}.md")

    with open(filepath, "w") as f:
        f.write("# LinkedIn Profile Analysis\n\n")
        f.write(f"**Date:** {datetime.now().strftime('%B %d, %Y')}\n\n")
        f.write("## Profile Analysis\n\n")
        f.write(profile_analysis)
        f.write("\n\n---\n\n")
        f.write("## Post & Activity Analysis\n\n")
        f.write(post_analysis)

    console.print(f"\n[green]✅ Results saved to:[/green] {filepath}")


# ─── Manual Input Mode (if you don't want to use Apify) ──────
def get_manual_profile_input() -> dict:
    """Let the user paste/enter profile details manually."""
    console.print(Panel("[bold yellow]Manual Profile Input Mode[/bold yellow]", expand=False))
    console.print("Enter your LinkedIn profile details below. Press Enter to skip a field.\n")

    profile = {}
    for section in PROFILE_SECTIONS:
        label = section.replace("_", " ").title()
        value = input(f"  {label}: ").strip()
        if value:
            profile[section] = value

    return profile


def main():
    """Main entry point."""
    console.print(Panel("[bold magenta]🔍 LinkedIn Profile Analyzer[/bold magenta]", expand=False))

    issues = config.validate_config()
    if issues:
        console.print("[yellow]⚠️  Config issues (some features may not work):[/yellow]")
        for i in issues:
            console.print(f"   • {i}")
        console.print()

    console.print("[bold]Choose input method:[/bold]")
    console.print("  1. Scrape profile via Apify (automatic)")
    console.print("  2. Enter profile details manually")
    console.print("  3. Load from a JSON file")

    choice = input("\nYour choice (1/2/3): ").strip()

    if choice == "1":
        url = input("LinkedIn Profile URL (or press Enter for your profile): ").strip()
        url = url or config.MY_LINKEDIN_URL
        profile_data = fetch_profile_via_apify(url)
    elif choice == "2":
        profile_data = get_manual_profile_input()
    elif choice == "3":
        path = input("Path to JSON file: ").strip()
        with open(path) as f:
            profile_data = json.load(f)
    else:
        console.print("[red]Invalid choice.[/red]")
        return

    if not profile_data:
        console.print("[red]No profile data to analyze.[/red]")
        return

    console.print("\n[cyan]Analyzing profile with AI...[/cyan]")
    profile_analysis = analyze_profile_with_ai(profile_data)

    console.print("[cyan]Analyzing recent posts...[/cyan]")
    post_analysis = analyze_recent_posts(profile_data)

    display_results(profile_analysis, post_analysis)
    save_results(profile_analysis, post_analysis)


if __name__ == "__main__":
    main()
