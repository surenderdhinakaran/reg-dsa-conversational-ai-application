from app.graph import (
    _build_company_recommendation_sql,
    _build_forecast_training_sql,
    _ensure_desc_order_nulls_last,
    _extract_hierarchy_filters_from_question,
    _enforce_reporting_tone,
    _has_implicit_geo_phrase,
    _format_filter_ambiguity_question,
    _looks_like_filter_correction,
    _mentions_category_dimension,
    _mentions_customer_dimension,
    _mentions_product_dimension,
    _mentions_productgroup_dimension,
    _forecast_geo_scope_clarification_question,
    _should_prefer_cluster_over_country_for_forecast,
    _should_attempt_forecast_customer_brand_remap,
    _try_remap_unqualified_forecast_taxonomy_to_category,
    _merge_hierarchy_filters,
    _uppercase_business_filter_sql_literals,
)
from app.filter_value_resolver import FilterValueResolver


def test_build_forecast_training_sql_uppercases_filter_literals():
    schema_tables = [
        {
            "table": "HEXA_DEV.VW_GENAI_REVENUE_SUMMARY",
            "columns": [
                {"name": "FINANCIALYEAR", "type": "NUMBER"},
                {"name": "FY_MONTHNO", "type": "NUMBER"},
                {"name": "EMAILID", "type": "TEXT"},
                {"name": "COMPANYNAME", "type": "TEXT"},
                {"name": "COUNTRYNAME", "type": "TEXT"},
                {"name": "REGION_CLUSTER", "type": "TEXT"},
                {"name": "NETSALES_FP", "type": "NUMBER"},
            ],
        }
    ]
    forecast_plan = {
        "table": "HEXA_DEV.VW_GENAI_REVENUE_SUMMARY",
        "metric_column": "NETSALES_FP",
        "year_column": "FINANCIALYEAR",
        "month_column": "FY_MONTHNO",
        "email_column": "EMAILID",
        "filter_columns": {
            "company": "COMPANYNAME",
            "country": "COUNTRYNAME",
            "cluster": "REGION_CLUSTER",
        },
        "driver_columns": [],
    }

    sql, _ = _build_forecast_training_sql(
        schema_tables=schema_tables,
        user_email="user@example.com",
        metric="revenue",
        hierarchy_filters={
            "company": "Acme ltd",
            "country": "saudi arabia, uae",
            "cluster": "middle east",
        },
        breakdown_column=None,
        forecast_plan=forecast_plan,
    )

    assert "EMAILID ILIKE 'user@example.com'" in sql
    assert "COMPANYNAME ILIKE 'Acme ltd'" in sql
    assert "COUNTRYNAME ILIKE 'saudi arabia'" in sql
    assert "COUNTRYNAME ILIKE 'uae'" in sql
    assert "REGION_CLUSTER ILIKE 'middle east'" in sql


def test_build_company_recommendation_sql_uppercases_company_filter():
    schema_tables = [
        {
            "table": "HEXA_DEV.VW_GENAI_REVENUE_SUMMARY",
            "columns": [
                {"name": "FINANCIALYEAR", "type": "NUMBER"},
                {"name": "FY_MONTHNO", "type": "NUMBER"},
                {"name": "EMAILID", "type": "TEXT"},
                {"name": "COMPANYNAME", "type": "TEXT"},
                {"name": "NETSALES_FP", "type": "NUMBER"},
                {"name": "CUSTOMERNAME", "type": "TEXT"},
                {"name": "PRODUCT", "type": "TEXT"},
                {"name": "PRODUCTGROUP", "type": "TEXT"},
            ],
        }
    ]

    sql = _build_company_recommendation_sql(
        schema_tables=schema_tables,
        user_email="user@example.com",
        company_name="Acme ltd",
        year_window=3,
        max_rows=100,
    )

    assert "EMAILID ILIKE 'user@example.com'" in sql
    assert "COMPANYNAME ILIKE 'Acme ltd'" in sql


def test_uppercase_business_filter_sql_literals_updates_customer_and_brand_filters():
    sql = """
    SELECT BUSINESSBRAND, SUM(NETSALES_FP) AS REVENUE, SUM(GROSSMARGIN_FP) AS PROFIT
    FROM HEXA_DEV.VW_GENAI_REVENUE_SUMMARY
    WHERE EMAILID = 'Test.PBI@redingtongroup.com'
      AND CUSTOMERNAME = 'jarir book store'
      AND BUSINESSBRAND ILIKE 'hp supplies'
    GROUP BY BUSINESSBRAND
    """.strip()

    normalized = _uppercase_business_filter_sql_literals(sql)

    assert "EMAILID = 'Test.PBI@redingtongroup.com'" in normalized
    assert "CUSTOMERNAME = 'JARIR BOOK STORE'" in normalized
    assert "BUSINESSBRAND ILIKE 'HP SUPPLIES'" in normalized


def test_uppercase_business_filter_sql_literals_updates_in_lists():
    sql = """
    SELECT COUNTRYNAME, SUM(NETSALES_FP) AS REVENUE
    FROM HEXA_DEV.VW_GENAI_REVENUE_SUMMARY
    WHERE COUNTRYNAME IN ('saudi arabia', 'uae')
    GROUP BY COUNTRYNAME
    """.strip()

    normalized = _uppercase_business_filter_sql_literals(sql)

    assert "COUNTRYNAME IN ('SAUDI ARABIA', 'UAE')" in normalized


def test_desc_order_by_adds_nulls_last():
    sql = """
    SELECT BUSINESSBRAND, SUM(NETSALES_FP) AS "Net Sales"
    FROM HEXA_DEV.VW_GENAI_REVENUE_SUMMARY
    GROUP BY BUSINESSBRAND
    ORDER BY "Net Sales" DESC
    LIMIT 10
    """.strip()

    normalized = _ensure_desc_order_nulls_last(sql)

    assert 'ORDER BY "Net Sales" DESC NULLS LAST' in normalized


def test_customer_correction_extracts_customer_filter_and_forces_retrieval_shape():
    question = "the customer is called emerging business"

    assert _extract_hierarchy_filters_from_question(question) == {
        "customer": "emerging business"
    }
    assert _looks_like_filter_correction(question)


def test_business_unit_question_does_not_create_country_filter():
    question = "Can you analyze the performance of a business unit emerging business"

    assert _extract_hierarchy_filters_from_question(question) == {
        "bu": "emerging business"
    }

    merged = _merge_hierarchy_filters(
        {
            "bu": "Emerging Business",
            "country": "a business unit emerging business",
        },
        question,
    )

    assert merged == {"bu": "Emerging Business"}


def test_enforce_reporting_tone_removes_process_narration():
    answer = """
    On evaluating the results, revenue increased by 12%.
    - I found that margin declined in FY2024.
    - Based on my analysis, UAE is the strongest country.
    """.strip()

    cleaned = _enforce_reporting_tone(answer)

    assert "On evaluating" not in cleaned
    assert "I found" not in cleaned
    assert "Based on my analysis" not in cleaned
    assert "Revenue increased by 12%" in cleaned
    assert "Margin declined in FY2024" in cleaned
    assert "UAE is the strongest country" in cleaned


def test_enforce_reporting_tone_replaces_raw_column_names_with_business_labels():
    answer = (
        "Deep Insight (Why)\n"
        "- Losses may relate to SALES_PROMOTION, PRICE_REBATES from VW_GENAI_GROSSMARGIN_SUMMARY.\n"
        "- CUSTOMERSEGMENT and INVENTORY_WRITEOFF could also affect margin.\n"
        "- NETSALES_RETURN_FP, PROVISION_COGS, and NET_STOCK_PROVISION may also contribute."
    )

    cleaned = _enforce_reporting_tone(answer)

    assert "SALES_PROMOTION" not in cleaned
    assert "PRICE_REBATES" not in cleaned
    assert "VW_GENAI_GROSSMARGIN_SUMMARY" not in cleaned
    assert "CUSTOMERSEGMENT" not in cleaned
    assert "INVENTORY_WRITEOFF" not in cleaned
    assert "NETSALES_RETURN_FP" not in cleaned
    assert "PROVISION_COGS" not in cleaned
    assert "NET_STOCK_PROVISION" not in cleaned
    assert "sales promotion" in cleaned
    assert "price rebates" in cleaned
    assert "gross margin summary" in cleaned
    assert "customer segment" in cleaned
    assert "inventory write-off" in cleaned
    assert "sales returns" in cleaned
    assert "cost provisions" in cleaned
    assert "stock provisions" in cleaned


class _DummySettings:
    filter_cache_max_values_per_column = 20000
    filter_match_min_confidence = 0.72


class _DummySnowflake:
    pass


class _ResolverForTest(FilterValueResolver):
    def __init__(self, values_by_column):
        self._settings = _DummySettings()
        self._snowflake = _DummySnowflake()
        self._schema_tables = []
        self._values_by_column = values_by_column
        self._table_names_by_column = {}
        self._aliases = type("_Aliases", (), {"load": lambda _self: {}})()

    def _candidate_values_for_raw(self, column: str, raw_value: str) -> list[str]:
        return self._values_by_column.get(column, [])


def test_resolve_filters_reports_ambiguous_customer_matches():
    resolver = _ResolverForTest(
        {
            "CUSTOMERNAME": [
                "AFAQ ALO TELECOM EST",
                "AFAQ ALO TELECOMM EST",
                "UNRELATED CUSTOMER",
            ]
        }
    )

    resolved, matches, ambiguities = resolver.resolve_filters_with_ambiguity(
        {"customer": "AFAQ ALO TELECOM"}
    )

    assert resolved == {}
    assert matches == []
    assert len(ambiguities) == 1
    assert [option.matched_value for option in ambiguities[0].options] == [
        "AFAQ ALO TELECOM EST",
        "AFAQ ALO TELECOMM EST",
    ]


def test_trailing_uae_question_extracts_and_resolves_canonical_country_filter():
    question = "Show the top brands for the current financial year for UAE"

    assert _extract_hierarchy_filters_from_question(question) == {
        "country": "UTD.ARAB EMIR."
    }
    assert _merge_hierarchy_filters({"country": "UAE"}, question) == {
        "country": "UTD.ARAB EMIR."
    }

    resolver = _ResolverForTest({"COUNTRYNAME": ["SAUDI ARABIA", "UTD.ARAB EMIR."]})
    resolver._aliases = type(
        "_Aliases",
        (),
        {"load": lambda _self: {"COUNTRYNAME": {"uae": "UTD.ARAB EMIR."}}},
    )()

    resolved, matches, ambiguities = resolver.resolve_filters_with_ambiguity({"country": "UAE"})

    assert resolved == {"country": "UTD.ARAB EMIR."}
    assert [match.matched_value for match in matches] == ["UTD.ARAB EMIR."]
    assert ambiguities == []


def test_format_filter_ambiguity_question_handles_multiple_filters():
    question = _format_filter_ambiguity_question(
        [
            {
                "key": "customer",
                "input_value": "AFAQ ALO TELECOM",
                "options": [
                    {"matched_value": "AFAQ ALO TELECOM EST", "confidence": 0.86},
                    {"matched_value": "AFAQ ALO TELECOMM EST", "confidence": 0.86},
                ],
            },
            {
                "key": "brand",
                "input_value": "HP",
                "options": [
                    {"matched_value": "HP INC", "confidence": 0.9},
                    {"matched_value": "HPI", "confidence": 0.88},
                ],
            },
        ]
    )

    assert "customer 'AFAQ ALO TELECOM'" in question
    assert "'AFAQ ALO TELECOM EST'" in question
    assert "'AFAQ ALO TELECOMM EST'" in question
    assert "brand 'HP'" in question
    assert "'HP INC'" in question
    assert "'HPI'" in question


def test_mentions_customer_dimension_detects_explicit_customer_only():
    assert _mentions_customer_dimension("forecast revenue for customer Microsoft in UAE")
    assert not _mentions_customer_dimension("forecast revenue for Microsoft in UAE")


def test_forecast_customer_brand_remap_guard_is_disabled_for_non_forecast_intents():
    assert not _should_attempt_forecast_customer_brand_remap(
        intent="data_query",
        question="show revenue for Microsoft in UAE",
        filters={"customer": "Microsoft"},
        resolved={},
        ambiguities=[object()],
    )


def test_forecast_customer_brand_remap_guard_allows_forecast_brand_style_queries():
    assert _should_attempt_forecast_customer_brand_remap(
        intent="forecast",
        question="forecast revenue for Microsoft in UAE",
        filters={"customer": "Microsoft"},
        resolved={},
        ambiguities=[object()],
    )


def test_forecast_region_precedence_prefers_cluster_when_country_not_explicit():
    assert _should_prefer_cluster_over_country_for_forecast(
        intent="forecast",
        question="Forecast Region UAE revenue for next 2 financial years",
        filters={"cluster": "UAE", "country": "UTD.ARAB EMIR."},
    )


def test_forecast_region_precedence_keeps_country_when_country_is_explicit():
    assert not _should_prefer_cluster_over_country_for_forecast(
        intent="forecast",
        question="Forecast Region UAE and Country UAE revenue for next 2 financial years",
        filters={"cluster": "UAE", "country": "UTD.ARAB EMIR."},
    )


def test_forecast_region_precedence_does_not_apply_to_non_forecast_queries():
    assert not _should_prefer_cluster_over_country_for_forecast(
        intent="data_query",
        question="Show Region UAE revenue",
        filters={"cluster": "UAE", "country": "UTD.ARAB EMIR."},
    )


def test_forecast_geo_scope_clarification_sentence_is_stable():
    assert _forecast_geo_scope_clarification_question() == (
        "For this forecast context, should this value be treated as Region Cluster or Country?"
    )
    assert _forecast_geo_scope_clarification_question("UAE") == (
        "For this forecast context, should UAE be treated as Region Cluster or Country?"
    )


def test_category_smartphones_question_does_not_infer_country_filter():
    assert _extract_hierarchy_filters_from_question(
        "Forecast billed quantity for category smartphones for next two years"
    ) == {"category": "smartphones"}


def test_category_smartphones_question_is_not_treated_as_implicit_geo_phrase():
    assert not _has_implicit_geo_phrase(
        "Forecast billed quantity for category smartphones for next two years"
    )


def test_mentions_taxonomy_dimensions_detect_only_explicit_dimension_words():
    assert _mentions_category_dimension("Forecast billed quantity for category smartphones")
    assert _mentions_productgroup_dimension("Forecast billed quantity for product group smartphones")
    assert _mentions_product_dimension("Forecast billed quantity for product iphone")
    assert not _mentions_category_dimension("Forecast billed quantity for smartphones")
    assert not _mentions_productgroup_dimension("Forecast billed quantity for smartphones")
    assert not _mentions_product_dimension("Forecast billed quantity for smartphones")


def test_unqualified_forecast_taxonomy_term_prefers_category_over_product():
    resolver = _ResolverForTest(
        {
            "CATEGORY": ["SMARTPHONES"],
            "PRODUCT": ["X TOUCH SMARTPHONES DIV-X2"],
        }
    )

    remapped = _try_remap_unqualified_forecast_taxonomy_to_category(
        intent="forecast",
        question="Forecast billed quantity for smartphones for the next two years",
        filters={"product": "smartphones"},
        resolved={"product": "X TOUCH SMARTPHONES DIV-X2"},
        filter_resolver=resolver,
    )

    assert remapped == {"category": "SMARTPHONES"}


def test_explicit_product_forecast_term_does_not_remap_to_category():
    resolver = _ResolverForTest(
        {
            "CATEGORY": ["SMARTPHONES"],
            "PRODUCT": ["X TOUCH SMARTPHONES DIV-X2"],
        }
    )

    remapped = _try_remap_unqualified_forecast_taxonomy_to_category(
        intent="forecast",
        question="Forecast billed quantity for product smartphones for the next two years",
        filters={"product": "smartphones"},
        resolved={"product": "X TOUCH SMARTPHONES DIV-X2"},
        filter_resolver=resolver,
    )

    assert remapped is None
