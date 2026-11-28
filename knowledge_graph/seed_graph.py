from knowledge_graph.connection import database, get_driver

SEED_TAG = "demo_v1"

# label -> [(id, name, description)]
NODES = {
    "LoanProduct": [
        ("PROD_PERSONAL", "Demo Personal Loan (fictional)", "Unsecured personal loan, 6-60 months."),
        ("PROD_BUSINESS", "Demo Small Business Loan (fictional)", "Loan for small businesses, 12-84 months."),
    ],
    "EligibilityCondition": [
        ("COND_REGULAR_INCOME", "Regular verifiable income", "Applicant must show a regular monthly income."),
        ("COND_EMPLOYMENT_12M", "12 months in current job", "At least 12 months with the current employer."),
        ("COND_DTI_40", "Installment at most 40% of income", "Monthly installment must not exceed 40% of monthly income."),
        ("COND_NO_RECENT_DELAYS", "No serious payment delays", "No payment delay over 90 days in the last 24 months."),
        ("COND_BUSINESS_2Y", "Business operating 2+ years", "The business must have operated for at least 2 years."),
    ],
    "RequiredDocument": [
        ("DOC_NATIONAL_ID", "National ID copy", "Valid government-issued identity document."),
        ("DOC_PAYSLIPS", "Last 3 payslips", "Proof of income from the employer."),
        ("DOC_BANK_STATEMENTS", "6 months of bank statements", "Statements from the applicant's main account."),
        ("DOC_COMMERCIAL_REG", "Commercial registration", "Business registration certificate."),
        ("DOC_TAX_RETURNS", "Last 2 tax returns", "Business tax returns for the last two years."),
    ],
    "Policy": [
        ("POL_AFFORDABILITY", "Affordability policy (fictional)", "Loans must be affordable from verified income."),
        ("POL_KYC", "Know-your-customer policy (fictional)", "Every applicant's identity must be verified."),
        ("POL_CREDIT_HISTORY", "Credit history policy (fictional)", "Past repayment behaviour is reviewed."),
        ("POL_BUSINESS_LENDING", "Business lending policy (fictional)", "Extra checks for lending to businesses."),
    ],
    "FinancialConcept": [
        ("FC_DTI", "Debt-to-income ratio", "Share of monthly income that goes to debt repayments."),
        ("FC_CREDIT_HISTORY", "Credit history", "Record of how a borrower repaid past credit."),
    ],
}

# (from_id, RELATIONSHIP, to_id)
EDGES = [
    ("PROD_PERSONAL", "HAS_CONDITION", "COND_REGULAR_INCOME"),
    ("PROD_PERSONAL", "HAS_CONDITION", "COND_EMPLOYMENT_12M"),
    ("PROD_PERSONAL", "HAS_CONDITION", "COND_DTI_40"),
    ("PROD_PERSONAL", "HAS_CONDITION", "COND_NO_RECENT_DELAYS"),
    ("PROD_BUSINESS", "HAS_CONDITION", "COND_BUSINESS_2Y"),
    ("PROD_BUSINESS", "HAS_CONDITION", "COND_DTI_40"),
    ("PROD_BUSINESS", "HAS_CONDITION", "COND_NO_RECENT_DELAYS"),
    ("PROD_PERSONAL", "REQUIRES_DOCUMENT", "DOC_NATIONAL_ID"),
    ("PROD_PERSONAL", "REQUIRES_DOCUMENT", "DOC_PAYSLIPS"),
    ("PROD_PERSONAL", "REQUIRES_DOCUMENT", "DOC_BANK_STATEMENTS"),
    ("PROD_BUSINESS", "REQUIRES_DOCUMENT", "DOC_NATIONAL_ID"),
    ("PROD_BUSINESS", "REQUIRES_DOCUMENT", "DOC_COMMERCIAL_REG"),
    ("PROD_BUSINESS", "REQUIRES_DOCUMENT", "DOC_TAX_RETURNS"),
    ("PROD_BUSINESS", "REQUIRES_DOCUMENT", "DOC_BANK_STATEMENTS"),
    ("COND_REGULAR_INCOME", "GOVERNED_BY", "POL_AFFORDABILITY"),
    ("COND_EMPLOYMENT_12M", "GOVERNED_BY", "POL_AFFORDABILITY"),
    ("COND_DTI_40", "GOVERNED_BY", "POL_AFFORDABILITY"),
    ("COND_NO_RECENT_DELAYS", "GOVERNED_BY", "POL_CREDIT_HISTORY"),
    ("COND_BUSINESS_2Y", "GOVERNED_BY", "POL_BUSINESS_LENDING"),
    ("DOC_NATIONAL_ID", "GOVERNED_BY", "POL_KYC"),
    ("DOC_PAYSLIPS", "GOVERNED_BY", "POL_AFFORDABILITY"),
    ("FC_DTI", "EXPLAINS", "COND_DTI_40"),
    ("FC_CREDIT_HISTORY", "EXPLAINS", "COND_NO_RECENT_DELAYS"),
    ("FC_DTI", "RELATED_TO", "FC_CREDIT_HISTORY"),
]


def seed():
    # Labels and relationship types below come only from the constants above, never from user input.
    with get_driver() as driver:
        db = database()
        driver.execute_query("MATCH (n {seed: $tag}) DETACH DELETE n", tag=SEED_TAG, database_=db)
        for label, rows in NODES.items():
            driver.execute_query(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE", database_=db)
            driver.execute_query(
                f"UNWIND $rows AS r MERGE (n:{label} {{id: r[0]}}) "
                "SET n.name = r[1], n.description = r[2], n.fictional = true, n.seed = $tag",
                rows=rows, tag=SEED_TAG, database_=db,
            )
        for a, rel, b in EDGES:
            driver.execute_query(
                f"MATCH (a {{id: $a, seed: $tag}}), (b {{id: $b, seed: $tag}}) MERGE (a)-[:{rel}]->(b)",
                a=a, b=b, tag=SEED_TAG, database_=db,
            )
        records, _, _ = driver.execute_query(
            "MATCH (n {seed: $tag}) OPTIONAL MATCH (n)-[r]->() RETURN count(DISTINCT n) AS nodes, count(r) AS rels",
            tag=SEED_TAG, database_=db,
        )
    print(f"Seeded {records[0]['nodes']} nodes and {records[0]['rels']} relationships.")


if __name__ == "__main__":
    seed()
