from risklens.agent import report_node
def test_agent_report_requires_evidence():
    report=report_node({"steps":[],"validation":{},"findings":[]})["report"]
    assert report["status"]=="REVIEW_REQUIRED"
    assert report["limitations"]
