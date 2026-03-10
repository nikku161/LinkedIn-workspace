"""
post_analytics.py — Analyze your LinkedIn post performance.
Tells you what works, what doesn't, and how to optimize your content strategy.
"""

import json
import os
from datetime import datetime

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown
from openai import OpenAI

import config

console = Console()


# ═══════════════════════════════════════════════════════════════
# DATA INPUT — Multiple ways to get your post analytics
# ═══════════════════════════════════════════════════════════════

def load_analytics_from_csv(filepath: str) -> pd.DataFrame:
    """
    Load post analytics exported from LinkedIn or a third-party tool.
    Expected columns: date, content, impressions, likes, comments, shares, clicks
    """
    df = pd.read_csv(filepath)
    console.print(f"[green]Loaded {len(df)} posts from CSV[/green]")
    return df


def load_analytics_from_json(filepath: str) -> pd.DataFrame:
    """Load analytics from a JSON file."""
    with open(filepath) as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    console.print(f"[green]Loaded {len(df)} posts from JSON[/green]")
    return df


def manual_input_posts() -> pd.DataFrame:
    """Manually enter post data for analysis."""
    console.print(Panel("[yellow]Manual Post Entry[/yellow]", expand=False))
    console.print("Enter your posts one by one. Type 'DONE' to finish.\n")

    posts = []
    while True:
        console.print(f"[bold]--- Post #{len(posts) + 1} ---[/bold]")
        content = input("Post content (or 'DONE'): ").strip()
        if content.upper() == "DONE":
            break

        impressions = input("  Impressions: ").strip()
        likes = input("  Likes: ").strip()
        comments = input("  Comments: ").strip()
        shares = input("  Shares/Reposts: ").strip()
        date = input("  Date posted (YYYY-MM-DD, or Enter to skip): ").strip()

        posts.append({
            "content": content,
            "impressions": int(impressions) if impressions.isdigit() else 0,
            "likes": int(likes) if likes.isdigit() else 0,
            "comments": int(comments) if comments.isdigit() else 0,
            "shares": int(shares) if shares.isdigit() else 0,
            "date": date or "N/A",
        })

    return pd.DataFrame(posts)


def scrape_analytics_via_apify(profile_url: str) -> pd.DataFrame:
    """
    Scrape your LinkedIn posts and their engagement metrics via Apify.
    """
    from apify_client import ApifyClient

    client = ApifyClient(config.APIFY_API_TOKEN)

    console.print(f"[cyan]Scraping post analytics for:[/cyan] {profile_url}")

    run_input = {
        "profileUrls": [profile_url],
        "proxyConfiguration": {"useApifyProxy": True},
    }

    try:
        run = client.actor(config.APIFY_LINKEDIN_PROFILE_SCRAPER).call(run_input=run_input)
        items = list(client.dataset(run["defaultDatasetId"]).iterate_items())

        if not items:
            console.print("[red]No data returned.[/red]")
            return pd.DataFrame()

        profile = items[0]
        posts = profile.get("posts", profile.get("activity", []))

        if not posts:
            console.print("[yellow]No posts found in scraped data.[/yellow]")
            return pd.DataFrame()

        df = pd.DataFrame(posts)
        console.print(f"[green]Found {len(df)} posts[/green]")
        return df

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════
# ANALYTICS CALCULATIONS
# ═══════════════════════════════════════════════════════════════

def calculate_metrics(df: pd.DataFrame) -> dict:
    """Calculate key engagement metrics from post data."""
    metrics = {}

    # Normalize column names
    col_map = {}
    for col in df.columns:
        lower = col.lower().strip()
        if "impression" in lower or "view" in lower:
            col_map["impressions"] = col
        elif "like" in lower or "reaction" in lower:
            col_map["likes"] = col
        elif "comment" in lower:
            col_map["comments"] = col
        elif "share" in lower or "repost" in lower:
            col_map["shares"] = col
        elif "click" in lower:
            col_map["clicks"] = col
        elif "content" in lower or "text" in lower or "post" in lower:
            col_map["content"] = col
        elif "date" in lower or "time" in lower or "published" in lower:
            col_map["date"] = col

    # Basic stats
    for metric in ["impressions", "likes", "comments", "shares", "clicks"]:
        if metric in col_map:
            col = col_map[metric]
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
            metrics[f"total_{metric}"] = int(df[col].sum())
            metrics[f"avg_{metric}"] = round(df[col].mean(), 1)
            metrics[f"max_{metric}"] = int(df[col].max())
            metrics[f"median_{metric}"] = round(df[col].median(), 1)

    # Engagement rate
    if "impressions" in col_map and "likes" in col_map:
        imp_col = col_map["impressions"]
        likes_col = col_map["likes"]
        comments_col = col_map.get("comments")

        engagement = df[likes_col].copy()
        if comments_col:
            engagement += df[comments_col]

        df["_engagement_rate"] = (engagement / df[imp_col].replace(0, 1)) * 100
        metrics["avg_engagement_rate"] = round(df["_engagement_rate"].mean(), 2)
        metrics["best_engagement_rate"] = round(df["_engagement_rate"].max(), 2)

    metrics["total_posts"] = len(df)
    metrics["_col_map"] = col_map

    return metrics


def identify_top_posts(df: pd.DataFrame, metrics: dict, top_n: int = 5) -> pd.DataFrame:
    """Identify the top performing posts by engagement rate."""
    if "_engagement_rate" in df.columns:
        return df.nlargest(top_n, "_engagement_rate")
    elif "likes" in metrics.get("_col_map", {}):
        col = metrics["_col_map"]["likes"]
        return df.nlargest(top_n, col)
    return df.head(top_n)


def identify_worst_posts(df: pd.DataFrame, metrics: dict, bottom_n: int = 5) -> pd.DataFrame:
    """Identify the worst performing posts."""
    if "_engagement_rate" in df.columns:
        return df.nsmallest(bottom_n, "_engagement_rate")
    elif "likes" in metrics.get("_col_map", {}):
        col = metrics["_col_map"]["likes"]
        return df.nsmallest(bottom_n, col)
    return df.tail(bottom_n)


# ═══════════════════════════════════════════════════════════════
# AI-POWERED ANALYSIS
# ═══════════════════════════════════════════════════════════════

def deep_analysis_with_ai(df: pd.DataFrame, metrics: dict) -> str:
    """
    Send all post data + metrics to AI for comprehensive analysis.
    """
    client = OpenAI(api_key=config.OPENAI_API_KEY)

    # Prepare data summary
    col_map = metrics.get("_col_map", {})
    content_col = col_map.get("content", None)

    posts_summary = []
    for _, row in df.iterrows():
        post_info = {}
        if content_col:
            text = str(row[content_col])[:200]  # truncate long posts
            post_info["content_preview"] = text
        for metric, col in col_map.items():
            if metric != "content":
                post_info[metric] = row[col]
        if "_engagement_rate" in df.columns:
            post_info["engagement_rate"] = round(row["_engagement_rate"], 2)
        posts_summary.append(post_info)

    system_prompt = """You are a LinkedIn analytics expert and content strategist.
Analyze the post performance data and provide a COMPREHENSIVE report:

1. **Performance Summary Dashboard**
   - Key metrics overview
   - Trend direction (improving, declining, flat)

2. **What's Working (Top Performers Analysis)**
   - Common themes in top posts
   - Content format patterns (length, structure, media type)
   - Topic analysis — which topics resonate
   - Hook analysis — what hooks work best

3. **What's NOT Working (Underperformers Analysis)**
   - Common issues in low-performing posts
   - Topics that don't resonate
   - Format/length issues

4. **Engagement Patterns**
   - Optimal post length
   - Best posting times/days (if data available)
   - Content types ranked by performance
   - Engagement rate benchmarks vs industry average

5. **Content Strategy Recommendations**
   - Top 5 content themes to double down on
   - Topics to stop posting about
   - Ideal posting frequency
   - Content mix recommendation (% educational, personal, promotional, etc.)

6. **Growth Forecast**
   - Projected growth if recommendations are followed
   - Quick wins for immediate improvement

7. **Action Plan**
   - Week 1-2 immediate actions
   - Month 1 strategy
   - 90-day content calendar outline

Be specific with numbers and reference actual post content where possible."""

    # Clean metrics for display (remove internal keys)
    display_metrics = {k: v for k, v in metrics.items() if not k.startswith("_")}

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        temperature=config.OPENAI_TEMPERATURE,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Aggregate Metrics:\n{json.dumps(display_metrics, indent=2)}\n\n"
                    f"Individual Post Data ({len(posts_summary)} posts):\n"
                    f"{json.dumps(posts_summary, indent=2, default=str)}"
                ),
            },
        ],
    )

    return response.choices[0].message.content


# ═══════════════════════════════════════════════════════════════
# DISPLAY
# ═══════════════════════════════════════════════════════════════

def display_metrics_dashboard(metrics: dict):
    """Display a dashboard of key metrics."""
    console.print(Panel("[bold green]📊 METRICS DASHBOARD[/bold green]", expand=False))

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    display_order = [
        ("total_posts", "Total Posts"),
        ("total_impressions", "Total Impressions"),
        ("avg_impressions", "Avg Impressions/Post"),
        ("max_impressions", "Best Impressions"),
        ("total_likes", "Total Likes"),
        ("avg_likes", "Avg Likes/Post"),
        ("total_comments", "Total Comments"),
        ("avg_comments", "Avg Comments/Post"),
        ("total_shares", "Total Shares"),
        ("avg_engagement_rate", "Avg Engagement Rate"),
        ("best_engagement_rate", "Best Engagement Rate"),
    ]

    for key, label in display_order:
        if key in metrics:
            value = metrics[key]
            if "rate" in key:
                value = f"{value}%"
            elif isinstance(value, float):
                value = f"{value:,.1f}"
            else:
                value = f"{value:,}"
            table.add_row(label, str(value))

    console.print(table)


def display_top_posts(top_df: pd.DataFrame, metrics: dict, title: str = "🏆 Top Performing Posts"):
    """Display top/worst posts in a table."""
    col_map = metrics.get("_col_map", {})
    content_col = col_map.get("content")

    table = Table(title=title, show_lines=True)
    table.add_column("#", style="dim", width=4)
    if content_col:
        table.add_column("Content Preview", max_width=40)
    for metric in ["impressions", "likes", "comments"]:
        if metric in col_map:
            table.add_column(metric.title(), justify="right")
    if "_engagement_rate" in top_df.columns:
        table.add_column("Eng. Rate", justify="right", style="bold yellow")

    for i, (_, row) in enumerate(top_df.iterrows(), 1):
        vals = [str(i)]
        if content_col:
            vals.append(str(row[content_col])[:50] + "...")
        for metric in ["impressions", "likes", "comments"]:
            if metric in col_map:
                vals.append(str(int(row[col_map[metric]])))
        if "_engagement_rate" in top_df.columns:
            vals.append(f"{row['_engagement_rate']:.2f}%")
        table.add_row(*vals)

    console.print(table)


# ═══════════════════════════════════════════════════════════════
# EXPORT
# ═══════════════════════════════════════════════════════════════

def export_full_report(metrics: dict, analysis: str, df: pd.DataFrame):
    """Export the full analytics report."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Markdown report
    md_path = os.path.join(config.OUTPUT_DIR, f"post_analytics_{timestamp}.md")
    display_metrics = {k: v for k, v in metrics.items() if not k.startswith("_")}

    with open(md_path, "w") as f:
        f.write("# LinkedIn Post Analytics Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%B %d, %Y %H:%M')}\n\n")
        f.write(f"**Posts Analyzed:** {metrics.get('total_posts', 'N/A')}\n\n")
        f.write("## Key Metrics\n\n")
        for k, v in display_metrics.items():
            f.write(f"- **{k.replace('_', ' ').title()}:** {v}\n")
        f.write("\n---\n\n")
        f.write("## AI Analysis\n\n")
        f.write(analysis)

    console.print(f"[green]✅ Report saved to:[/green] {md_path}")

    # CSV data
    csv_path = os.path.join(config.OUTPUT_DIR, f"post_data_{timestamp}.csv")
    df.to_csv(csv_path, index=False)
    console.print(f"[green]✅ Data saved to:[/green] {csv_path}")


# ═══════════════════════════════════════════════════════════════
# CHARTS (optional — uses matplotlib if available)
# ═══════════════════════════════════════════════════════════════

def generate_charts(df: pd.DataFrame, metrics: dict):
    """Generate performance charts."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend

        col_map = metrics.get("_col_map", {})
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("LinkedIn Post Analytics", fontsize=16, fontweight="bold")

        # 1. Impressions over time
        if "impressions" in col_map:
            ax = axes[0][0]
            imp_col = col_map["impressions"]
            ax.bar(range(len(df)), df[imp_col], color="#0077B5", alpha=0.7)
            ax.set_title("Impressions per Post")
            ax.set_xlabel("Post #")
            ax.set_ylabel("Impressions")

        # 2. Engagement rate
        if "_engagement_rate" in df.columns:
            ax = axes[0][1]
            ax.plot(range(len(df)), df["_engagement_rate"], color="#00A0DC", marker="o", markersize=4)
            ax.axhline(y=df["_engagement_rate"].mean(), color="red", linestyle="--", label="Average")
            ax.set_title("Engagement Rate per Post")
            ax.set_xlabel("Post #")
            ax.set_ylabel("Engagement Rate (%)")
            ax.legend()

        # 3. Likes vs Comments scatter
        if "likes" in col_map and "comments" in col_map:
            ax = axes[1][0]
            ax.scatter(df[col_map["likes"]], df[col_map["comments"]], color="#0077B5", alpha=0.6)
            ax.set_title("Likes vs Comments")
            ax.set_xlabel("Likes")
            ax.set_ylabel("Comments")

        # 4. Metrics distribution
        if "likes" in col_map:
            ax = axes[1][1]
            ax.hist(df[col_map["likes"]], bins=15, color="#00A0DC", alpha=0.7, edgecolor="white")
            ax.set_title("Likes Distribution")
            ax.set_xlabel("Likes")
            ax.set_ylabel("Frequency")

        plt.tight_layout()
        chart_path = os.path.join(config.OUTPUT_DIR, f"analytics_charts_{timestamp}.png")
        plt.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close()

        console.print(f"[green]✅ Charts saved to:[/green] {chart_path}")

    except ImportError:
        console.print("[yellow]matplotlib not installed. Skipping chart generation.[/yellow]")
    except Exception as e:
        console.print(f"[yellow]Chart generation failed: {e}[/yellow]")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    console.print(Panel("[bold magenta]📈 LinkedIn Post Analytics Analyzer[/bold magenta]", expand=False))

    issues = config.validate_config()
    if "OPENAI_API_KEY is not set in .env" in issues:
        console.print("[red]❌ OpenAI API key is required. Set it in .env[/red]")
        return

    console.print("[bold]How would you like to load your post data?[/bold]")
    console.print("  1. From a CSV file (LinkedIn export or manual)")
    console.print("  2. From a JSON file")
    console.print("  3. Enter post data manually")
    console.print("  4. Scrape from LinkedIn via Apify")

    choice = input("\nYour choice (1/2/3/4): ").strip()

    if choice == "1":
        path = input("Path to CSV file: ").strip()
        df = load_analytics_from_csv(path)
    elif choice == "2":
        path = input("Path to JSON file: ").strip()
        df = load_analytics_from_json(path)
    elif choice == "3":
        df = manual_input_posts()
    elif choice == "4":
        url = input("LinkedIn profile URL (or Enter for yours): ").strip()
        url = url or config.MY_LINKEDIN_URL
        df = scrape_analytics_via_apify(url)
    else:
        console.print("[red]Invalid choice.[/red]")
        return

    if df.empty:
        console.print("[red]No data to analyze.[/red]")
        return

    # Calculate metrics
    console.print("\n[cyan]Calculating metrics...[/cyan]")
    metrics = calculate_metrics(df)
    display_metrics_dashboard(metrics)

    # Top & worst posts
    top = identify_top_posts(df, metrics)
    worst = identify_worst_posts(df, metrics)
    display_top_posts(top, metrics, "🏆 Top Performing Posts")
    display_top_posts(worst, metrics, "📉 Lowest Performing Posts")

    # AI deep analysis
    console.print("\n[cyan]Running AI deep analysis...[/cyan]")
    analysis = deep_analysis_with_ai(df, metrics)
    console.print(Markdown(analysis))

    # Generate charts
    generate_charts(df, metrics)

    # Export
    export_full_report(metrics, analysis, df)


if __name__ == "__main__":
    main()
