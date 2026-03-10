"""
job_contact_scraper.py — Scrape jobs & key contacts from relevant companies.
Uses Apify actors to find job postings and decision-makers at target companies.
"""

import json
import os
from datetime import datetime

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from apify_client import ApifyClient
from openai import OpenAI

import config

console = Console()


# ═══════════════════════════════════════════════════════════════
# JOB SCRAPING
# ═══════════════════════════════════════════════════════════════

def scrape_linkedin_jobs(
    keywords: list[str],
    locations: list[str] = None,
    max_results: int = 50,
) -> list[dict]:
    """
    Scrape LinkedIn job postings using Apify.
    Returns a list of job dictionaries.
    """
    client = ApifyClient(config.APIFY_API_TOKEN)
    locations = locations or config.TARGET_LOCATIONS

    all_jobs = []
    for keyword in keywords:
        for location in locations:
            console.print(f"[cyan]Searching:[/cyan] '{keyword}' in {location}")

            run_input = {
                "searchKeywords": keyword,
                "location": location,
                "maxResults": max_results,
                "proxyConfiguration": {"useApifyProxy": True},
            }

            try:
                run = client.actor(config.APIFY_LINKEDIN_JOBS_SCRAPER).call(
                    run_input=run_input
                )
                items = list(client.dataset(run["defaultDatasetId"]).iterate_items())
                console.print(f"  [green]Found {len(items)} jobs[/green]")
                all_jobs.extend(items)
            except Exception as e:
                console.print(f"  [red]Error: {e}[/red]")

    return all_jobs


def scrape_company_contacts(
    company_urls: list[str],
) -> list[dict]:
    """
    Scrape company pages and extract key people (employees, decision-makers).
    """
    client = ApifyClient(config.APIFY_API_TOKEN)

    console.print(f"[cyan]Scraping {len(company_urls)} company pages...[/cyan]")

    run_input = {
        "companyUrls": company_urls,
        "proxyConfiguration": {"useApifyProxy": True},
    }

    try:
        run = client.actor(config.APIFY_LINKEDIN_COMPANY_SCRAPER).call(
            run_input=run_input
        )
        items = list(client.dataset(run["defaultDatasetId"]).iterate_items())
        return items
    except Exception as e:
        console.print(f"[red]Error scraping companies: {e}[/red]")
        return []


def find_contacts_via_google(
    company_name: str,
    role: str = "recruiter OR hiring manager",
) -> list[dict]:
    """
    Use Google search via Apify to find LinkedIn profiles of
    recruiters/hiring managers at a specific company.
    """
    client = ApifyClient(config.APIFY_API_TOKEN)

    query = f'site:linkedin.com/in "{company_name}" "{role}"'
    console.print(f"[cyan]Google search:[/cyan] {query}")

    run_input = {
        "queries": query,
        "maxPagesPerQuery": 3,
        "proxyConfiguration": {"useApifyProxy": True},
    }

    try:
        run = client.actor(config.APIFY_GOOGLE_SEARCH_SCRAPER).call(
            run_input=run_input
        )
        items = list(client.dataset(run["defaultDatasetId"]).iterate_items())
        return items
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        return []


# ═══════════════════════════════════════════════════════════════
# AI-POWERED ENRICHMENT
# ═══════════════════════════════════════════════════════════════

def enrich_jobs_with_ai(jobs: list[dict]) -> str:
    """
    Use AI to analyze scraped jobs and provide:
    - Best matches for your profile
    - Salary estimates
    - Application strategy per job
    """
    client = OpenAI(api_key=config.OPENAI_API_KEY)

    system_prompt = f"""You are a career advisor. Given these job postings and the candidate's 
target roles ({', '.join(config.TARGET_ROLES)}), provide:

1. **Top 10 Best Matches** — rank jobs by fit, explain why
2. **Application Priority** — which to apply first and why
3. **Salary Estimates** — estimate salary range for each top job
4. **Tailoring Tips** — how to customize resume/cover letter for each
5. **Red Flags** — any jobs to avoid and why
6. **Networking Targets** — which companies to prioritize for outreach"""

    # Truncate job data if too long
    jobs_text = json.dumps(jobs[:30], indent=2, default=str)
    if len(jobs_text) > 50000:
        jobs_text = jobs_text[:50000] + "\n... (truncated)"

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        temperature=config.OPENAI_TEMPERATURE,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Job postings:\n\n{jobs_text}"},
        ],
    )

    return response.choices[0].message.content


# ═══════════════════════════════════════════════════════════════
# OUTPUT & EXPORT
# ═══════════════════════════════════════════════════════════════

def display_jobs_table(jobs: list[dict]):
    """Display jobs in a rich table."""
    table = Table(title="📋 Scraped Jobs", show_lines=True)
    table.add_column("#", style="dim", width=4)
    table.add_column("Title", style="bold cyan", max_width=30)
    table.add_column("Company", style="green", max_width=20)
    table.add_column("Location", max_width=20)
    table.add_column("Posted", max_width=12)
    table.add_column("Link", max_width=40)

    for i, job in enumerate(jobs[:50], 1):
        table.add_row(
            str(i),
            job.get("title", "N/A"),
            job.get("company", job.get("companyName", "N/A")),
            job.get("location", "N/A"),
            job.get("postedAt", job.get("publishedAt", "N/A")),
            job.get("url", job.get("link", "N/A")),
        )

    console.print(table)


def save_to_csv(jobs: list[dict], filename: str = "jobs"):
    """Export jobs to CSV."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(config.OUTPUT_DIR, f"{filename}_{timestamp}.csv")

    df = pd.DataFrame(jobs)
    df.to_csv(filepath, index=False)
    console.print(f"[green]✅ Saved {len(jobs)} records to:[/green] {filepath}")
    return filepath


def save_analysis(analysis: str, filename: str = "job_analysis"):
    """Save AI analysis to markdown file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(config.OUTPUT_DIR, f"{filename}_{timestamp}.md")

    with open(filepath, "w") as f:
        f.write(f"# Job & Contact Analysis\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%B %d, %Y %H:%M')}\n\n")
        f.write(analysis)

    console.print(f"[green]✅ Analysis saved to:[/green] {filepath}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    console.print(Panel("[bold magenta]🔎 LinkedIn Job & Contact Scraper[/bold magenta]", expand=False))

    issues = config.validate_config()
    if "APIFY_API_TOKEN is not set in .env" in issues:
        console.print("[red]❌ Apify API token is required for this module. Set it in .env[/red]")
        return

    console.print("[bold]What would you like to do?[/bold]")
    console.print("  1. Scrape jobs by keywords")
    console.print("  2. Find contacts at specific companies")
    console.print("  3. Find recruiters/hiring managers via Google")
    console.print("  4. Full pipeline (jobs + contacts + AI analysis)")

    choice = input("\nYour choice (1/2/3/4): ").strip()

    if choice == "1":
        keywords_input = input("Job keywords (comma-separated): ").strip()
        keywords = [k.strip() for k in keywords_input.split(",")]
        locations_input = input("Locations (comma-separated, or Enter for defaults): ").strip()
        locations = [l.strip() for l in locations_input.split(",")] if locations_input else None

        jobs = scrape_linkedin_jobs(keywords, locations)
        display_jobs_table(jobs)
        save_to_csv(jobs)

    elif choice == "2":
        urls_input = input("Company LinkedIn URLs (comma-separated): ").strip()
        urls = [u.strip() for u in urls_input.split(",")]
        contacts = scrape_company_contacts(urls)
        save_to_csv(contacts, "contacts")

    elif choice == "3":
        company = input("Company name: ").strip()
        role = input("Role to search for (or Enter for 'recruiter OR hiring manager'): ").strip()
        role = role or "recruiter OR hiring manager"
        results = find_contacts_via_google(company, role)
        save_to_csv(results, "google_contacts")

    elif choice == "4":
        console.print("\n[bold cyan]Running full pipeline...[/bold cyan]\n")

        # Step 1: Scrape jobs
        jobs = scrape_linkedin_jobs(config.TARGET_ROLES)
        display_jobs_table(jobs)
        save_to_csv(jobs)

        # Step 2: Extract unique company URLs from jobs
        company_urls = list({
            job.get("companyUrl", job.get("companyLink", ""))
            for job in jobs if job.get("companyUrl") or job.get("companyLink")
        })[:20]  # limit to 20

        # Step 3: Scrape company contacts
        if company_urls:
            contacts = scrape_company_contacts(company_urls)
            save_to_csv(contacts, "contacts")

        # Step 4: AI analysis
        console.print("\n[cyan]Running AI analysis on jobs...[/cyan]")
        analysis = enrich_jobs_with_ai(jobs)
        console.print(analysis)
        save_analysis(analysis)

    else:
        console.print("[red]Invalid choice.[/red]")


if __name__ == "__main__":
    main()
