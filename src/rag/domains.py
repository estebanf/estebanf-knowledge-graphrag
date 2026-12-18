"""Shared domain vocabulary for automatic source and document classification."""

DOMAIN_DESCRIPTIONS = {
    "legal": "Contracts, laws, regulations, court material and legal analysis as the main subject.",
    "financial": "Finance, accounting, investing, markets and financial reporting; prefer banking or insurance when those are the main subject.",
    "medical": "Medicine, health care, clinical and biomedical material.",
    "general": "Content whose main subject does not fit any of the specific domains.",
    "insurance": "Insurance carriers, underwriting, claims, actuarial work, insurance products and operations.",
    "manufacturing": "Factories, industrial production, production planning, quality and manufacturing operations.",
    "banking": "Banks, deposits, lending, payments and banking products, services and operations.",
    "government": "Public-sector administration, public services, agencies and government operations.",
    "ai": "Artificial intelligence, machine learning, language models and AI agents as the main subject, rather than an incidental tool.",
    "digital_transformation": "Business-wide changes to operating models, services and ways of working through digital technology; prefer a narrower domain when it captures the main subject.",
    "automation": "Automating workflows, business processes or tasks, including RPA and orchestration, when automation itself is the main subject.",
    "cybersecurity": "Information security, cyber threats, security controls, identity protection and incident response.",
    "cloud": "Cloud infrastructure, platforms, architecture, migration and cloud operations as the main subject.",
    "erp": "Enterprise resource planning systems, ERP implementation, integration, migration and operations.",
    "crm": "Customer relationship management systems, sales/service platforms and CRM implementation or operations.",
    "saas": "Software-as-a-service products, subscription business models, delivery and SaaS operations as the main subject.",
    "modernization": "Updating or replacing legacy applications, systems and architecture; prefer ERP, CRM or cloud when that specific platform is the main subject.",
}

PROFILE_DOMAIN_DESCRIPTIONS = {
    **DOMAIN_DESCRIPTIONS,
    "policy": "Government or organisational policy, governance, standards and compliance rules as the main subject.",
}

DOMAIN_INSTRUCTIONS = (
    "Choose exactly one domain: the most relevant and specific value for the document's dominant subject. "
    "Judge the substance of the excerpt, not isolated keywords or incidental tools. "
    "Prefer banking or insurance over financial when that industry is central. "
    "For overlapping industry and technology domains, choose the one that best captures the document's main focus; "
    "do not automatically prefer an industry merely because it is mentioned. "
    "Prefer a specific platform or topic over digital_transformation or modernization when it captures the main focus. "
    "Use general only when none of the specific domains fits."
)

# Banking and insurance retain the processing treatment of financial documents.
HIGH_STAKES_DOMAINS = frozenset({"legal", "financial", "medical", "banking", "insurance"})


def domain_prompt(options: dict[str, str]) -> str:
    return DOMAIN_INSTRUCTIONS + "\n" + "\n".join(
        f"- {key}: {description}" for key, description in options.items()
    )
