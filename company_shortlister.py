"""
company_shortlister.py — Connect to Apify to shortlist & rank target companies.
Scrapes company data, filters by criteria, and uses AI to rank them.
"""

import json
import os
from datetime import datetime

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.prompt import Prompt, IntPrompt
from apify_client import ApifyClient
from openai import OpenAI

import config

console = Console()


# ═══════════════════════════════════════════════════════════════
# COMPANY DISCOVERY
# ═══════════════════════════════════════════════════════════════

def discover_companies_google(
    industry: str,
    location: str = "",
    extra_filters: str = "",
    max_pages: int = 5,
) -> list[dict]:
    """
    Use Google Search via Apify to discover companies in a given industry.
    """
    client = ApifyClient(config.APIFY_API_TOKEN)

    query = f'site:linkedin.com/company "{industry}"'
    if location:
        query += f' "{location}"'
    if extra_filters:
        query += f" {extra_filters}"

    console.print(f"[cyan]Discovering companies:[/cyan] {query}")

    run_input = {
        "queries": query,
        "maxPagesPerQuery": max_pages,
        "proxyConfiguration": {"useApifyProxy": True},
    }

    try:
        run = client.actor(config.APIFY_GOOGLE_SEARCH_SCRAPER).call(run_input=run_input)
        items = list(client.dataset(run["defaultDatasetId"]).iterate_items())
        console.print(f"[green]Found {len(items)} results[/green]")
        return items
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        return []


def scrape_company_details(company_urls: list[str]) -> list[dict]:
    """
    Scrape detailed company data from LinkedIn via Apify.
    """
    client = ApifyClient(config.APIFY_API_TOKEN)

    console.print(f"[cyan]Scraping details for {len(company_urls)} companies...[/cyan]")

    run_input = {
        "companyUrls": company_urls,
        "proxyConfiguration": {"useApifyProxy": True},
    }

    try:
        run = client.actor(config.APIFY_LINKEDIN_COMPANY_SCRAPER).call(run_input=run_input)
        items = list(client.dataset(run["defaultDatasetId"]).iterate_items())
        console.print(f"[green]Scraped {len(items)} company profiles[/green]")
        return items
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        return []


# ═══════════════════════════════════════════════════════════════
# FILTERING & SCORING
# ═══════════════════════════════════════════════════════════════

FILTER_CRITERIA = {
    "min_employees": 50,
    "max_employees": 10000,
    "preferred_industries": config.TARGET_INDUSTRIES,
    "preferred_locations": config.TARGET_LOCATIONS,
    "must_have_open_jobs": True,
}


def apply_filters(companies: list[dict], criteria: dict = None) -> list[dict]:
    """
    Filter companies based on size, industry, location, and job openings.
    """
    criteria = criteria or FILTER_CRITERIA
    filtered = []

    for company in companies:
        employee_count = company.get("employeeCount", company.get("staffCount", 0))
        industry = company.get("industry", "")
        location = company.get("headquarter", {}).get("city", "")
        has_jobs = company.get("jobCount", 0) > 0

        # Size filter
        if criteria.get("min_employees") and employee_count < criteria["min_employees"]:
            continue
        if criteria.get("max_employees") and employee_count > criteria["max_employees"]:
            continue

        # Industry filter (loose match)
        if criteria.get("preferred_industries"):
            industry_match = any(
                ind.lower() in industry.lower()
                for ind in criteria["preferred_industries"]
            )
        else:
            industry_match = True

        # Jobs filter
        if criteria.get("must_have_open_jobs") and not has_jobs:
            continue

        company["_filter_score"] = sum([
            industry_match * 30,
            (employee_count >= 100) * 10,
            has_jobs * 20,
        ])

        filtered.append(company)

    # Sort by score
    filtered.sort(key=lambda x: x.get("_filter_score", 0), reverse=True)
    return filtered


def rank_companies_with_ai(companies: list[dict], user_context: str = "") -> str:
    """
    Use AI to rank and provide insights on shortlisted companies.
    """
    client = OpenAI(api_key=config.OPENAI_API_KEY)

    system_prompt = f"""You are a career strategist. Given a list of companies and the user's 
target roles ({', '.join(config.TARGET_ROLES)}) and industries ({', '.join(config.TARGET_INDUSTRIES)}), 
provide:

1. **Tier 1 (Dream Companies)** — Top 5 companies to target first, with reasons
2. **Tier 2 (Strong Fits)** — Next 10 companies worth applying to
3. **Tier 3 (Worth Exploring)** — Companies to keep on radar
4. **Company Deep-Dive** — For each Tier 1 company, provide:
   - Culture insights
   - Growth trajectory
   - Best roles to target
   - How to get noticed (networking tips)
   - Interview preparation tips
5. **Outreach Templates** — Personalized connection request messages for each Tier 1 company
6. **Red Flags** — Companies to be cautious about

Additional user context: {user_context or 'None provided'}"""

    companies_text = json.dumps(companies[:40], indent=2, default=str)
    if len(companies_text) > 50000:
        companies_text = companies_text[:50000] + "\n... (truncated)"

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        temperature=config.OPENAI_TEMPERATURE,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Company data:\n\n{companies_text}"},
        ],
    )

    return response.choices[0].message.content


# ═══════════════════════════════════════════════════════════════
# DISPLAY & EXPORT
# ═══════════════════════════════════════════════════════════════

def display_companies_table(companies: list[dict]):
    """Show shortlisted companies in a table."""
    table = Table(title="🏢 Shortlisted Companies", show_lines=True)
    table.add_column("#", style="dim", width=4)
    table.add_column("Company", style="bold cyan", max_width=25)
    table.add_column("Industry", style="green", max_width=20)
    table.add_column("Size", max_width=10)
    table.add_column("Location", max_width=20)
    table.add_column("Jobs", max_width=6)
    table.add_column("Score", style="bold yellow", max_width=6)

    for i, c in enumerate(companies[:30], 1):
        table.add_row(
            str(i),
            c.get("name", c.get("companyName", "N/A")),
            c.get("industry", "N/A"),
            str(c.get("employeeCount", c.get("staffCount", "N/A"))),
            c.get("headquarter", {}).get("city", "N/A") if isinstance(c.get("headquarter"), dict) else "N/A",
            str(c.get("jobCount", "N/A")),
            str(c.get("_filter_score", "-")),
        )

    console.print(table)


def export_shortlist(companies: list[dict], analysis: str = ""):
    """Export shortlisted companies and analysis."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # CSV
    csv_path = os.path.join(config.OUTPUT_DIR, f"shortlisted_companies_{timestamp}.csv")
    df = pd.DataFrame(companies)
    df.to_csv(csv_path, index=False)
    console.print(f"[green]✅ CSV saved to:[/green] {csv_path}")

    # Markdown analysis
    if analysis:
        md_path = os.path.join(config.OUTPUT_DIR, f"company_analysis_{timestamp}.md")
        with open(md_path, "w") as f:
            f.write("# Company Shortlist Analysis\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%B %d, %Y %H:%M')}\n\n")
            f.write(f"**Total Companies Analyzed:** {len(companies)}\n\n---\n\n")
            f.write(analysis)
        console.print(f"[green]✅ Analysis saved to:[/green] {md_path}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    console.print(Panel("[bold magenta]🏢 Company Shortlister (Apify-Powered)[/bold magenta]", expand=False))

    issues = config.validate_config()
    if "APIFY_API_TOKEN is not set in .env" in issues:
        console.print("[red]❌ Apify API token is required. Set it in .env[/red]")
        return

    console.print("[bold]Choose mode:[/bold]")
    console.print("  1. Discover companies by industry (Google + LinkedIn)")
    console.print("  2. Analyze specific company URLs")
    console.print("  3. Load companies from CSV and rank with AI")

    choice = input("\nYour choice (1/2/3): ").strip()

    if choice == "1":
        industry = input("Industry/sector to search: ").strip()
        location = input("Location (optional): ").strip()
        extra = input("Extra search terms (optional): ").strip()

        # Step 1: Discover via Google
        search_results = discover_companies_google(industry, location, extra)

        # Extract LinkedIn company URLs
        company_urls = [
            r.get("url", "")
            for r in search_results
            if "linkedin.com/company" in r.get("url", "")
        ][:20]

        if not company_urls:
            console.print("[yellow]No LinkedIn company URLs found in search results.[/yellow]")
            return

        # Step 2: Scrape details
        companies = scrape_company_details(company_urls)

        # Step 3: Filter
        filtered = apply_filters(companies)
        display_companies_table(filtered)

        # Step 4: AI ranking
        if filtered:
            console.print("\n[cyan]Ranking companies with AI...[/cyan]")
            context = input("Any additional context about yourself? (optional): ").strip()
            analysis = rank_companies_with_ai(filtered, context)
            console.print(analysis)
            export_shortlist(filtered, analysis)

    elif choice == "2":
        urls_input = input("LinkedIn company URLs (comma-separated): ").strip()
        company_urls = [u.strip() for u in urls_input.split(",")]

        companies = scrape_company_details(company_urls)
        filtered = apply_filters(companies)
        display_companies_table(filtered)

        console.print("\n[cyan]Ranking with AI...[/cyan]")
        analysis = rank_companies_with_ai(filtered)
        console.print(analysis)
        export_shortlist(filtered, analysis)

    elif choice == "3":
        csv_path = input("Path to CSV file: ").strip()
        df = pd.read_csv(csv_path)
        companies = df.to_dict("records")

        filtered = apply_filters(companies)
        display_companies_table(filtered)

        console.print("\n[cyan]Ranking with AI...[/cyan]")
        analysis = rank_companies_with_ai(filtered)
        console.print(analysis)
        export_shortlist(filtered, analysis)

    else:
        console.print("[red]Invalid choice.[/red]")


if __name__ == "__main__":
    main()
