"""Standalone AI Marketing Campaign Analyst Agent."""

from .agent.orchestrator import CampaignAnalystAgent
from .analysis.campaign import CampaignAnalyzer
from .analysis.creative import CreativeAnalyzer
from .analysis.optimizer import BudgetOptimizer
from .config import AnalystConfig
from .data.ingestion import CampaignRepository
from .llm.providers import LLMClient
from .llm.usage import UsageLedger
from .tools.registry import ToolRegistry
from .validation.evidence import PlanValidator

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AnalystConfig",
    "BudgetOptimizer",
    "CampaignAnalystAgent",
    "CampaignAnalyzer",
    "CampaignRepository",
    "CreativeAnalyzer",
    "LLMClient",
    "PlanValidator",
    "ToolRegistry",
    "UsageLedger",
]
