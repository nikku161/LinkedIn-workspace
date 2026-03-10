"""
post_humanizer.py — Suggest, humanize & improve LinkedIn posts.
Takes a draft or topic and transforms it into engaging, human-sounding content.
"""

import json
import os
from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.markdown import Markdown
from openai import OpenAI

import config

console = Console()


# ═══════════════════════════════════════════════════════════════
# POST TEMPLATES & FRAMEWORKS
# ═══════════════════════════════════════════════════════════════

POST_FRAMEWORKS = {
    "hook_story_offer": {
        "name": "Hook → Story → Offer",
        "description": "Start with an attention-grabbing hook, tell a relatable story, end with a CTA",
        "structure": "Hook (1-2 lines) → Story (5-8 lines) → Key Takeaway → CTA",
    },
    "contrarian": {
        "name": "Contrarian Take",
        "description": "Challenge a popular belief in your industry",
        "structure": "Controversial statement → Why people believe the opposite → Your evidence → Nuanced conclusion",
    },
    "listicle": {
        "name": "Listicle / Tips",
        "description": "Numbered list of actionable tips",
        "structure": "Bold claim about # of tips → Tips (each with emoji) → Summary → CTA",
    },
    "personal_story": {
        "name": "Personal Story",
        "description": "Share a vulnerable, authentic personal experience",
        "structure": "Vulnerable opening → What happened → The struggle → The lesson → Encouragement",
    },
    "before_after": {
        "name": "Before vs After",
        "description": "Show transformation — yours or someone else's",
        "structure": "Before state → What changed → After state → How to replicate",
    },
    "data_insight": {
        "name": "Data-Driven Insight",
        "description": "Share an interesting stat or data point with analysis",
        "structure": "Surprising stat → Context → What it means → What to do about it",
    },
    "carousel_script": {
        "name": "Carousel / Document Post",
        "description": "Script for a multi-slide carousel post",
        "structure": "Cover slide hook → 6-10 content slides → Summary slide → CTA slide",
    },
}

TONE_OPTIONS = [
    "professional",
    "casual & conversational",
    "inspirational",
    "educational",
    "humorous",
    "thought-provoking",
    "storytelling",
    "authoritative",
]


# ═══════════════════════════════════════════════════════════════
# AI POST GENERATION & HUMANIZATION
# ═══════════════════════════════════════════════════════════════

def generate_post_from_topic(topic: str, framework: str = "hook_story_offer", tone: str = "casual & conversational") -> str:
    """Generate a LinkedIn post from a topic using a chosen framework and tone."""
    client = OpenAI(api_key=config.OPENAI_API_KEY)

    fw = POST_FRAMEWORKS.get(framework, POST_FRAMEWORKS["hook_story_offer"])

    system_prompt = f"""You are a top LinkedIn ghostwriter who creates viral, authentic posts.

RULES:
- Write like a REAL human, not a robot. Use natural language, contractions, and conversational flow.
- NO corporate jargon or buzzwords (synergy, leverage, paradigm shift, etc.)
- Use short paragraphs (1-2 sentences max per paragraph)
- Add line breaks between paragraphs for readability
- Start with a POWERFUL hook in the first line (this shows in the preview)
- Use emojis sparingly (1-3 max, only if natural)
- End with a question or CTA to drive engagement
- Keep it between 150-300 words (sweet spot for LinkedIn)
- Use the "{fw['name']}" framework: {fw['structure']}
- Tone: {tone}
- Don't use hashtags in the body — add 3-5 relevant hashtags at the very end
- Make it feel personal and authentic, like someone sharing genuine thoughts
- Avoid starting with "I" — start with the hook
- NEVER use phrases like "Let me tell you", "Here's the thing", "In today's world"
"""

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        temperature=0.85,  # slightly higher for creativity
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Write a LinkedIn post about: {topic}"},
        ],
    )

    return response.choices[0].message.content


def humanize_post(draft: str) -> str:
    """
    Take an AI-generated or stiff draft and make it sound 
    genuinely human, engaging, and natural.
    """
    client = OpenAI(api_key=config.OPENAI_API_KEY)

    system_prompt = """You are an expert at making LinkedIn posts sound authentically human.

Your job is to take a draft post and rewrite it to:
1. Remove any AI-sounding patterns (overly structured, robotic phrasing)
2. Add natural speech patterns — contractions, casual transitions, real emotion
3. Make it feel like someone typed this on their phone after having a genuine thought
4. Keep the core message but make the delivery feel authentic and personal
5. Fix formatting for LinkedIn (short paragraphs, line breaks, mobile-friendly)
6. Ensure the hook (first line) is scroll-stopping
7. Add a human touch — maybe a small imperfection, a relatable aside
8. The post should feel like a conversation, not a presentation

DON'T:
- Add emojis excessively  
- Make it longer than the original
- Use corporate buzzwords
- Start every sentence the same way
- Use "Imagine this:" or "Picture this:" type openings

Return ONLY the humanized post, nothing else."""

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        temperature=0.8,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Humanize this LinkedIn post:\n\n{draft}"},
        ],
    )

    return response.choices[0].message.content


def suggest_improvements(post: str) -> str:
    """
    Analyze an existing post and suggest specific improvements
    for better engagement.
    """
    client = OpenAI(api_key=config.OPENAI_API_KEY)

    system_prompt = """You are a LinkedIn content coach. Analyze this post and provide:

1. **Hook Score** (1-10) — How scroll-stopping is the first line?
2. **Readability Score** (1-10) — Is it easy to scan on mobile?
3. **Engagement Prediction** — Low / Medium / High / Viral potential
4. **Specific Improvements:**
   - Better hook alternatives (give 3 options)
   - Sentences to cut or shorten
   - Where to add line breaks
   - CTA improvements
   - Hashtag suggestions
5. **Rewritten Version** — Your improved version of the full post
6. **Best Time to Post** — When to publish for max engagement
7. **Content Pairing** — What to comment/engage with before posting to boost reach"""

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        temperature=config.OPENAI_TEMPERATURE,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze and improve this LinkedIn post:\n\n{post}"},
        ],
    )

    return response.choices[0].message.content


def generate_post_ideas(niche: str, count: int = 10) -> str:
    """Generate content ideas for a specific niche/topic area."""
    client = OpenAI(api_key=config.OPENAI_API_KEY)

    system_prompt = f"""You are a LinkedIn content strategist. Generate {count} unique post ideas
for someone in the "{niche}" space.

For each idea, provide:
1. **Topic/Angle** — one-line description
2. **Hook** — the exact first line to use
3. **Framework** — which post framework works best (story, listicle, contrarian, etc.)
4. **Why It Works** — why this will get engagement
5. **Best Day/Time** — when to post it

Make sure the ideas are diverse — mix educational, personal stories, data-driven, 
contrarian takes, and engagement-bait (in a good way).
Prioritize ideas that are likely to go viral or spark discussions."""

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        temperature=0.9,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Generate {count} LinkedIn post ideas for: {niche}"},
        ],
    )

    return response.choices[0].message.content


def generate_comment_strategy(post_topic: str) -> str:
    """
    Generate strategic comments to leave on other posts 
    BEFORE publishing yours (to boost reach via algorithm).
    """
    client = OpenAI(api_key=config.OPENAI_API_KEY)

    system_prompt = """You are a LinkedIn growth expert. The user is about to publish a post.
To maximize its reach, they should engage with related posts first.

Provide:
1. **Types of posts to engage with** — what topics/people to comment on
2. **5 thoughtful comment templates** — insightful comments that add value (not "Great post!")
3. **Engagement timing strategy** — when to comment vs when to post
4. **Profile visits strategy** — whose profiles to visit before posting
5. **Post-publish engagement plan** — what to do in the first 60 minutes after posting"""

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        temperature=config.OPENAI_TEMPERATURE,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"My upcoming post is about: {post_topic}"},
        ],
    )

    return response.choices[0].message.content


# ═══════════════════════════════════════════════════════════════
# OUTPUT
# ═══════════════════════════════════════════════════════════════

def save_post(content: str, label: str = "post"):
    """Save generated post to output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(config.OUTPUT_DIR, f"{label}_{timestamp}.md")

    with open(filepath, "w") as f:
        f.write(f"# LinkedIn Post — {label.replace('_', ' ').title()}\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%B %d, %Y %H:%M')}\n\n---\n\n")
        f.write(content)

    console.print(f"\n[green]✅ Saved to:[/green] {filepath}")


# ═══════════════════════════════════════════════════════════════
# MAIN MENU
# ═══════════════════════════════════════════════════════════════

def main():
    console.print(Panel("[bold magenta]✍️  LinkedIn Post Humanizer & Idea Generator[/bold magenta]", expand=False))

    issues = config.validate_config()
    if "OPENAI_API_KEY is not set in .env" in issues:
        console.print("[red]❌ OpenAI API key is required. Set it in .env[/red]")
        return

    while True:
        console.print("\n[bold]What would you like to do?[/bold]")
        console.print("  1. Generate a post from a topic")
        console.print("  2. Humanize an existing draft")
        console.print("  3. Get improvement suggestions for a post")
        console.print("  4. Generate content ideas for your niche")
        console.print("  5. Get a comment/engagement strategy")
        console.print("  6. Full workflow (generate → humanize → improve)")
        console.print("  7. Exit")

        choice = input("\nYour choice (1-7): ").strip()

        if choice == "1":
            topic = input("\nPost topic: ").strip()

            console.print("\n[bold]Available frameworks:[/bold]")
            for key, fw in POST_FRAMEWORKS.items():
                console.print(f"  • {key}: {fw['name']} — {fw['description']}")
            framework = input(f"\nFramework (or Enter for 'hook_story_offer'): ").strip() or "hook_story_offer"

            console.print(f"\n[bold]Tone options:[/bold] {', '.join(TONE_OPTIONS)}")
            tone = input(f"Tone (or Enter for 'casual & conversational'): ").strip() or "casual & conversational"

            console.print("\n[cyan]Generating post...[/cyan]")
            post = generate_post_from_topic(topic, framework, tone)
            console.print(Panel(post, title="Generated Post", border_style="green"))
            save_post(post, "generated_post")

        elif choice == "2":
            console.print("\nPaste your draft (type 'END' on a new line when done):")
            lines = []
            while True:
                line = input()
                if line.strip().upper() == "END":
                    break
                lines.append(line)
            draft = "\n".join(lines)

            console.print("\n[cyan]Humanizing...[/cyan]")
            humanized = humanize_post(draft)
            console.print(Panel(humanized, title="Humanized Post", border_style="green"))
            save_post(humanized, "humanized_post")

        elif choice == "3":
            console.print("\nPaste your post (type 'END' on a new line when done):")
            lines = []
            while True:
                line = input()
                if line.strip().upper() == "END":
                    break
                lines.append(line)
            post = "\n".join(lines)

            console.print("\n[cyan]Analyzing post...[/cyan]")
            suggestions = suggest_improvements(post)
            console.print(Markdown(suggestions))
            save_post(suggestions, "post_improvements")

        elif choice == "4":
            niche = input("\nYour niche/topic area: ").strip()
            count = input("How many ideas? (default 10): ").strip()
            count = int(count) if count.isdigit() else 10

            console.print("\n[cyan]Generating ideas...[/cyan]")
            ideas = generate_post_ideas(niche, count)
            console.print(Markdown(ideas))
            save_post(ideas, "content_ideas")

        elif choice == "5":
            topic = input("\nWhat's your upcoming post about? ").strip()

            console.print("\n[cyan]Creating engagement strategy...[/cyan]")
            strategy = generate_comment_strategy(topic)
            console.print(Markdown(strategy))
            save_post(strategy, "engagement_strategy")

        elif choice == "6":
            topic = input("\nPost topic: ").strip()

            # Step 1: Generate
            console.print("\n[cyan]Step 1/3: Generating post...[/cyan]")
            raw_post = generate_post_from_topic(topic)
            console.print(Panel(raw_post, title="[dim]Raw Generated Post[/dim]", border_style="dim"))

            # Step 2: Humanize
            console.print("\n[cyan]Step 2/3: Humanizing...[/cyan]")
            humanized = humanize_post(raw_post)
            console.print(Panel(humanized, title="Humanized Post", border_style="green"))

            # Step 3: Suggest improvements
            console.print("\n[cyan]Step 3/3: Analyzing for improvements...[/cyan]")
            improvements = suggest_improvements(humanized)
            console.print(Markdown(improvements))

            # Save all
            full_output = f"## Raw Generated Post\n\n{raw_post}\n\n---\n\n"
            full_output += f"## Humanized Version\n\n{humanized}\n\n---\n\n"
            full_output += f"## Improvement Suggestions\n\n{improvements}"
            save_post(full_output, "full_post_workflow")

        elif choice == "7":
            console.print("[green]Bye! Go post something great. 🚀[/green]")
            break

        else:
            console.print("[red]Invalid choice.[/red]")


if __name__ == "__main__":
    main()
