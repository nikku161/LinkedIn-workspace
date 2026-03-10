"""
humanize.py — Quick shortcut to humanize a LinkedIn post.
Wrapper around post_humanizer.py for fast one-off usage.

Usage:
    python humanize.py "Your draft post text here"
    python humanize.py  (interactive mode)
"""

import sys
from post_humanizer import humanize_post, suggest_improvements, save_post
from rich.console import Console
from rich.panel import Panel

console = Console()


def main():
    console.print(Panel("[bold magenta]⚡ Quick Post Humanizer[/bold magenta]", expand=False))

    # Accept post as command-line argument or interactively
    if len(sys.argv) > 1:
        draft = " ".join(sys.argv[1:])
    else:
        console.print("Paste your post draft (type 'END' on a new line when done):\n")
        lines = []
        while True:
            line = input()
            if line.strip().upper() == "END":
                break
            lines.append(line)
        draft = "\n".join(lines)

    if not draft.strip():
        console.print("[red]No text provided.[/red]")
        return

    console.print("\n[cyan]Humanizing your post...[/cyan]\n")
    humanized = humanize_post(draft)
    console.print(Panel(humanized, title="✅ Humanized Post", border_style="green"))

    # Ask if they want improvement tips too
    want_tips = input("\nWant improvement suggestions too? (y/n): ").strip().lower()
    if want_tips == "y":
        console.print("\n[cyan]Analyzing for improvements...[/cyan]\n")
        suggestions = suggest_improvements(humanized)
        console.print(suggestions)

    save_post(humanized, "quick_humanized")


if __name__ == "__main__":
    main()
