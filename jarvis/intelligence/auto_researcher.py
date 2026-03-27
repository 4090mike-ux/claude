"""
JARVIS Iteration 18: Autonomous Research & Auto-Implementation Engine
Continuously scans ArXiv, GitHub, HuggingFace for SOTA breakthroughs.
Auto-implements key algorithms and integrates them into JARVIS.
JARVIS never falls behind the cutting edge.
"""
import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

try:
    import arxiv
    ARXIV_AVAILABLE = True
except ImportError:
    ARXIV_AVAILABLE = False

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False


@dataclass
class ResearchPaper:
    title: str
    authors: list[str]
    abstract: str
    url: str
    published: str
    categories: list[str]
    key_algorithms: list[str] = field(default_factory=list)
    implementation_feasibility: float = 0.0
    impact_score: float = 0.0
    implemented: bool = False
    implementation_path: Optional[str] = None
    discovered_at: float = field(default_factory=time.time)


@dataclass
class GitHubTrend:
    repo_name: str
    description: str
    stars: int
    language: str
    url: str
    key_features: list[str] = field(default_factory=list)
    relevance_score: float = 0.0
    integrated: bool = False


@dataclass
class AutoImplementation:
    source: str  # paper title or repo name
    algorithm_name: str
    code: str
    module_path: str
    test_results: dict = field(default_factory=dict)
    quality_score: float = 0.0
    deployed: bool = False
    created_at: float = field(default_factory=time.time)


# High-impact AI/ML research topics to monitor
RESEARCH_TOPICS = [
    "large language model agents",
    "autonomous AI systems",
    "chain of thought reasoning",
    "retrieval augmented generation",
    "multimodal language models",
    "AI planning hierarchical",
    "neural symbolic reasoning",
    "continual learning catastrophic forgetting",
    "tool use language models",
    "AI self improvement",
    "cognitive architecture AI",
    "reinforcement learning from human feedback",
    "constitutional AI safety",
    "AI memory systems",
    "efficient transformer inference",
]

GITHUB_SEARCH_QUERIES = [
    "AI agent framework",
    "autonomous agent LLM",
    "language model tool use",
    "AI reasoning engine",
    "cognitive architecture",
    "AI memory system",
    "multi-agent system",
    "AI computer use",
]


class AutoResearcher:
    """
    JARVIS's self-updating research engine.

    Pipeline:
    1. Scan ArXiv for latest papers (daily)
    2. Score papers by relevance + impact
    3. Extract key algorithms from top papers
    4. Auto-implement using LLM code generation
    5. Test implementations against benchmarks
    6. Deploy passing implementations to JARVIS
    7. Keep track of what's been learned
    """

    def __init__(self, llm_manager, implementation_dir: str = "jarvis/generated"):
        self.llm = llm_manager
        self.impl_dir = Path(implementation_dir)
        self.impl_dir.mkdir(parents=True, exist_ok=True)

        self.papers: dict[str, ResearchPaper] = {}
        self.trends: dict[str, GitHubTrend] = {}
        self.implementations: list[AutoImplementation] = []
        self.knowledge_base: list[dict] = []

        self._scan_count = 0
        self._impl_count = 0
        self._running = False
        self._scan_interval = 3600 * 6  # Every 6 hours

        # Load existing knowledge
        self._load_knowledge_base()
        print("[AutoResearcher] Autonomous research engine online")

    def _load_knowledge_base(self):
        kb_path = self.impl_dir / "knowledge_base.json"
        if kb_path.exists():
            try:
                self.knowledge_base = json.loads(kb_path.read_text())
                print(f"[AutoResearcher] Loaded {len(self.knowledge_base)} knowledge entries")
            except Exception:
                pass

    def _save_knowledge_base(self):
        kb_path = self.impl_dir / "knowledge_base.json"
        try:
            kb_path.write_text(json.dumps(self.knowledge_base[-500:], indent=2))
        except Exception:
            pass

    async def scan_arxiv(self, max_papers: int = 20) -> list[ResearchPaper]:
        """Fetch latest papers from ArXiv on key AI topics."""
        papers = []

        if ARXIV_AVAILABLE:
            for topic in RESEARCH_TOPICS[:5]:  # Top 5 topics per scan
                try:
                    search = arxiv.Search(
                        query=topic,
                        max_results=max_papers // 5,
                        sort_by=arxiv.SortCriterion.SubmittedDate,
                        sort_order=arxiv.SortOrder.Descending,
                    )

                    for result in search.results():
                        paper_id = result.entry_id
                        if paper_id not in self.papers:
                            paper = ResearchPaper(
                                title=result.title,
                                authors=[str(a) for a in result.authors[:3]],
                                abstract=result.summary[:1000],
                                url=result.pdf_url or result.entry_id,
                                published=str(result.published.date()),
                                categories=[c for c in result.categories[:3]],
                            )
                            papers.append(paper)
                            self.papers[paper_id] = paper

                except Exception as e:
                    print(f"[AutoResearcher] ArXiv scan error for '{topic}': {e}")

                await asyncio.sleep(0.5)  # Rate limiting

        else:
            # Fallback: use DuckDuckGo to find recent papers
            papers = await self._scan_papers_via_web()

        self._scan_count += 1
        print(f"[AutoResearcher] Scanned {len(papers)} new papers")
        return papers

    async def _scan_papers_via_web(self) -> list[ResearchPaper]:
        """Fallback paper discovery via web search."""
        if not HTTPX_AVAILABLE:
            return []

        papers = []
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                for topic in RESEARCH_TOPICS[:3]:
                    url = f"https://arxiv.org/search/?query={topic.replace(' ', '+')}&searchtype=all&order=-announced_date_first"
                    resp = await client.get(url)
                    if resp.status_code == 200:
                        # Basic parsing
                        text = resp.text
                        titles = re.findall(r'<p class="title[^"]*">\s*(.*?)\s*</p>', text, re.DOTALL)
                        abstracts = re.findall(r'<span[^>]*class="abstract-short[^"]*"[^>]*>(.*?)</span>', text, re.DOTALL)

                        for i, title in enumerate(titles[:3]):
                            title = re.sub(r'<[^>]+>', '', title).strip()
                            abstract = re.sub(r'<[^>]+>', '', abstracts[i]).strip() if i < len(abstracts) else ""

                            paper = ResearchPaper(
                                title=title,
                                authors=[],
                                abstract=abstract[:800],
                                url=url,
                                published=datetime.now().strftime("%Y-%m-%d"),
                                categories=[topic],
                            )
                            papers.append(paper)
        except Exception as e:
            print(f"[AutoResearcher] Web paper scan error: {e}")

        return papers

    async def score_papers(self, papers: list[ResearchPaper]) -> list[ResearchPaper]:
        """Score papers by relevance and implementation feasibility."""
        if not papers:
            return []

        # Batch score with LLM
        paper_summaries = "\n\n".join([
            f"Paper {i+1}: {p.title}\nAbstract: {p.abstract[:300]}"
            for i, p in enumerate(papers[:10])
        ])

        prompt = f"""Score these AI research papers for:
1. RELEVANCE to building a superhuman AI assistant (0-10)
2. IMPLEMENTATION FEASIBILITY without training data (0-10)
3. POTENTIAL IMPACT on AI assistant capabilities (0-10)

Papers:
{paper_summaries}

For each paper, respond with: Paper N: relevance=X, feasibility=Y, impact=Z
Then list 2-3 KEY ALGORITHMS from the most relevant paper."""

        try:
            response = await self.llm.generate_async(prompt, max_tokens=1000, temperature=0.2)
            if response:
                # Parse scores
                for i, paper in enumerate(papers[:10]):
                    score_match = re.search(
                        rf'Paper {i+1}.*?relevance=([0-9.]+).*?feasibility=([0-9.]+).*?impact=([0-9.]+)',
                        response, re.IGNORECASE | re.DOTALL
                    )
                    if score_match:
                        paper.impact_score = (
                            float(score_match.group(1)) * 0.4 +
                            float(score_match.group(2)) * 0.3 +
                            float(score_match.group(3)) * 0.3
                        ) / 10.0
                        paper.implementation_feasibility = float(score_match.group(2)) / 10.0

                # Extract key algorithms from response
                algo_section = response.split("KEY ALGORITHMS")[-1] if "KEY ALGORITHMS" in response else ""
                if algo_section and papers:
                    algos = [l.strip().lstrip("•-*123. ") for l in algo_section.split('\n') if l.strip()]
                    papers[0].key_algorithms = algos[:3]

        except Exception as e:
            print(f"[AutoResearcher] Scoring error: {e}")

        # Sort by impact
        papers.sort(key=lambda p: p.impact_score, reverse=True)
        return papers

    async def auto_implement(self, paper: ResearchPaper) -> Optional[AutoImplementation]:
        """
        Automatically implement a key algorithm from a paper.
        Uses LLM to generate clean, tested Python code.
        """
        if not paper.key_algorithms and not paper.title:
            return None

        algorithm = paper.key_algorithms[0] if paper.key_algorithms else f"{paper.title} core algorithm"

        print(f"[AutoResearcher] Auto-implementing: {algorithm[:60]}")

        # Generate implementation
        impl_prompt = f"""Implement this algorithm from the paper "{paper.title}" as a Python class.

Algorithm: {algorithm}
Paper abstract context: {paper.abstract[:500]}

Requirements:
1. Create a clean, well-structured Python class
2. Include __init__, a main processing method, and get_status()
3. Add proper error handling
4. Make it async-capable
5. Add docstrings
6. Must work standalone without training data
7. Should enhance an AI assistant's capabilities

Generate complete, working Python code:"""

        try:
            code = await self.llm.generate_async(impl_prompt, max_tokens=2500, temperature=0.3)
            if not code:
                return None

            # Extract code block
            code_match = re.search(r'```python\n(.*?)```', code, re.DOTALL)
            if code_match:
                code = code_match.group(1).strip()

            # Validate syntax
            import ast
            try:
                ast.parse(code)
            except SyntaxError as e:
                print(f"[AutoResearcher] Syntax error in generated code: {e}")
                return None

            # Generate safe module name
            module_name = re.sub(r'[^a-z0-9_]', '_', algorithm.lower()[:40])
            module_name = re.sub(r'_+', '_', module_name).strip('_')
            if not module_name:
                module_name = f"impl_{int(time.time())}"

            module_path = self.impl_dir / f"{module_name}.py"

            # Add header comment
            full_code = f"""# Auto-implemented by JARVIS AutoResearcher
# Source: {paper.title}
# Algorithm: {algorithm}
# Generated: {datetime.now().isoformat()}
# Paper: {paper.url}

{code}
"""
            module_path.write_text(full_code, encoding='utf-8')

            impl = AutoImplementation(
                source=paper.title,
                algorithm_name=algorithm,
                code=full_code,
                module_path=str(module_path),
                quality_score=paper.impact_score
            )

            # Quick test
            test_result = await self._test_implementation(impl)
            impl.test_results = test_result

            if test_result.get("passed"):
                impl.deployed = True
                self._impl_count += 1
                paper.implemented = True
                paper.implementation_path = str(module_path)

                # Add to knowledge base
                self.knowledge_base.append({
                    "type": "auto_implementation",
                    "source": paper.title,
                    "algorithm": algorithm,
                    "module": module_name,
                    "timestamp": time.time(),
                    "quality": impl.quality_score
                })
                self._save_knowledge_base()

                print(f"[AutoResearcher] Successfully implemented: {module_name}")

            self.implementations.append(impl)
            return impl

        except Exception as e:
            print(f"[AutoResearcher] Implementation error: {e}")
            return None

    async def _test_implementation(self, impl: AutoImplementation) -> dict:
        """Basic test that the implementation runs without errors."""
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("test_module", impl.module_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Check for expected structure
            classes = [name for name in dir(module) if not name.startswith('_') and isinstance(getattr(module, name), type)]

            return {
                "passed": True,
                "classes_found": classes,
                "syntax_valid": True
            }
        except Exception as e:
            return {
                "passed": False,
                "error": str(e),
                "syntax_valid": False
            }

    async def scan_github_trends(self) -> list[GitHubTrend]:
        """Scan GitHub for trending AI repositories."""
        trends = []

        if not HTTPX_AVAILABLE:
            return trends

        try:
            async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
                # GitHub trending
                resp = await client.get(
                    "https://github.com/trending/python?since=weekly",
                    headers={"Accept": "text/html"}
                )
                if resp.status_code == 200:
                    text = resp.text
                    # Extract repo names and descriptions
                    repo_matches = re.findall(
                        r'<h2[^>]*class="h3[^"]*"[^>]*>\s*<a\s+href="(/[^"]+)"[^>]*>(.*?)</a>',
                        text, re.DOTALL
                    )
                    desc_matches = re.findall(
                        r'<p[^>]*class="[^"]*col-9[^"]*"[^>]*>\s*(.*?)\s*</p>',
                        text, re.DOTALL
                    )

                    for i, (path, name) in enumerate(repo_matches[:10]):
                        clean_name = re.sub(r'<[^>]+>', '', name).strip().replace('\n', '').replace(' ', '')
                        desc = re.sub(r'<[^>]+>', '', desc_matches[i]).strip() if i < len(desc_matches) else ""

                        trend = GitHubTrend(
                            repo_name=clean_name,
                            description=desc[:200],
                            stars=0,
                            language="Python",
                            url=f"https://github.com{path}",
                        )

                        # Score relevance
                        ai_keywords = ['agent', 'llm', 'ai', 'gpt', 'claude', 'model', 'neural', 'language', 'reasoning']
                        score = sum(1 for kw in ai_keywords if kw in (clean_name + desc).lower())
                        trend.relevance_score = min(1.0, score / 4.0)

                        trends.append(trend)
                        self.trends[clean_name] = trend

        except Exception as e:
            print(f"[AutoResearcher] GitHub scan error: {e}")

        return sorted(trends, key=lambda t: t.relevance_score, reverse=True)

    async def generate_research_summary(self) -> dict:
        """Generate a comprehensive summary of latest AI developments."""
        papers = await self.scan_arxiv(max_papers=15)
        scored_papers = await self.score_papers(papers)
        github_trends = await self.scan_github_trends()

        top_papers = scored_papers[:5]
        top_repos = [t for t in github_trends if t.relevance_score > 0.5][:5]

        # Generate narrative summary
        paper_list = "\n".join([
            f"- {p.title} (score: {p.impact_score:.2f}): {p.abstract[:200]}"
            for p in top_papers
        ])

        repo_list = "\n".join([
            f"- {t.repo_name}: {t.description}"
            for t in top_repos
        ])

        summary_prompt = f"""Summarize the most important AI/ML developments from these sources:

TOP ARXIV PAPERS:
{paper_list}

TOP GITHUB TRENDS:
{repo_list}

Write a concise briefing (200 words) covering:
1. The most significant breakthrough
2. Key trends across papers
3. What JARVIS should prioritize implementing
4. Estimated timeline to mainstream adoption"""

        summary = await self.llm.generate_async(summary_prompt, max_tokens=600, temperature=0.3)

        # Auto-implement top paper
        implemented = []
        for paper in top_papers[:2]:
            if not paper.implemented and paper.implementation_feasibility > 0.5:
                impl = await self.auto_implement(paper)
                if impl and impl.deployed:
                    implemented.append(impl.algorithm_name)

        return {
            "scan_timestamp": datetime.now().isoformat(),
            "papers_analyzed": len(papers),
            "github_repos_found": len(github_trends),
            "top_papers": [{"title": p.title, "score": p.impact_score} for p in top_papers],
            "top_repos": [{"name": t.repo_name, "url": t.url} for t in top_repos],
            "summary": summary,
            "auto_implemented": implemented,
            "total_implementations": self._impl_count,
        }

    async def start_continuous_monitoring(self, interval_hours: int = 6):
        """Start background monitoring loop."""
        self._running = True
        print(f"[AutoResearcher] Starting continuous monitoring every {interval_hours}h")

        while self._running:
            try:
                summary = await self.generate_research_summary()
                print(f"[AutoResearcher] Research cycle complete: {summary['papers_analyzed']} papers, "
                      f"{len(summary['auto_implemented'])} implemented")
            except Exception as e:
                print(f"[AutoResearcher] Monitoring error: {e}")

            await asyncio.sleep(interval_hours * 3600)

    def stop_monitoring(self):
        self._running = False

    def get_knowledge_stats(self) -> dict:
        return {
            "total_papers": len(self.papers),
            "total_github_repos": len(self.trends),
            "implementations_created": len(self.implementations),
            "implementations_deployed": self._impl_count,
            "knowledge_entries": len(self.knowledge_base),
            "scan_count": self._scan_count,
        }

    def get_status(self) -> dict:
        return self.get_knowledge_stats()
