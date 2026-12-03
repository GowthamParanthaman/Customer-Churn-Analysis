                            (
                                c for c in ["Business_Risk_Category", "Business_Risk_Category_x"]
                                if c in customer_segmentation.columns
                            ),
                            None
                        )
                        if possible_business_col:
                            business_lookup = customer_segmentation[
                                [ID_COLUMN, possible_business_col]
                            ].copy()
                            business_lookup[ID_COLUMN] = (
                                business_lookup[ID_COLUMN].astype(str).str.strip()
                            )
                            business_lookup = business_lookup.drop_duplicates(
                                subset=ID_COLUMN
                            )
                            results = results.merge(
                                business_lookup,
                                on=ID_COLUMN,
                                how="left",
                                validate="many_to_one"
                            )
                            results.rename(
                                columns={possible_business_col: "Business_Risk_Category"},
                                inplace=True
                            )
                            results["Business_Risk_Category"] = (
                                results["Business_Risk_Category"].fillna(
                                    "Not Available - New Customer / ID Not Matched"
                                )
                            )
                        else:
                            results["Business_Risk_Category"] = (
                                "Not Available - Business Risk Column Missing"
                            )
                    else:
                        results["Business_Risk_Category"] = (
                            "Not Available - Historical Segmentation Missing"
                        )

                    st.success("Batch prediction completed!")
                    st.dataframe(results.head(100), use_container_width=True)

                    high_risk = results[results["ML_Risk_Category"] == "High Risk"].copy()
                    st.subheader("Batch prediction summary")
                    b1, b2, b3 = st.columns(3)
                    b1.metric("Customers scored", f"{len(results):,}")
                    b2.metric("High-risk customers", f"{len(high_risk):,}")
                    b3.metric(
                        "High-risk share",
                        format_percent(len(high_risk) / len(results) * 100 if len(results) else 0)
                    )

                    full_csv = results.to_csv(index=False).encode("utf-8")
                    high_csv = high_risk.to_csv(index=False).encode("utf-8")

                    d1, d2 = st.columns(2)
                    d1.download_button(
                        "⬇️ Download all predictions",
                        data=full_csv,
                        file_name="customer_churn_batch_predictions.csv",
                        mime="text/csv"
                    )
                    d2.download_button(
                        "⬇️ Download high-risk customers",
                        data=high_csv,
                        file_name="high_risk_customers.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error(f"Could not process uploaded CSV: {error}")
            st.info(
                "Check that the CSV has all required model columns and that numeric "
                "columns such as tenure, MonthlyCharges and TotalCharges contain valid "
                "numbers or blanks. Blank numeric cells are converted to missing values "
                "and handled by the model pipeline's imputer."
            )


# ============================================================
# TAB 5 — RETENTION ACTION PLAN
# ============================================================
with tab_actions:
    st.header("Evidence-based retention action plan")

    if recommendations is not None:
        st.subheader("Recommendations generated in notebook 09")
        st.dataframe(recommendations, use_container_width=True)
        st.download_button(
            "⬇️ Download retention action plan",
            data=recommendations.to_csv(index=False).encode("utf-8"),
            file_name="customer_retention_action_plan.csv",
            mime="text/csv"
        )
    else:
        st.warning(
            "Recommendation CSV not found. Expected `reports/business_recommendations.csv` "
            "or `reports/business_action_plan.csv`."
        )

    st.subheader("Operational guidance")
    st.markdown(
        """
        1. **High risk:** prioritize a human review and contact the customer to understand the concern.
        2. **Medium risk:** run a proactive check-in and resolve service friction early.
        3. **Low risk:** continue standard engagement; do not assume churn is impossible.
        4. Record the intervention, customer response, cost and subsequent churn outcome.
        5. Evaluate retention campaigns using a controlled test where possible.
        """
    )
    st.warning(
        "The IBM Telco dataset is observational. These patterns show association, "
        "not proof that a particular offer or intervention will prevent churn."
    )


# ============================================================
# 6. FOOTER
# ============================================================
st.divider()
st.caption(
    "Built for analytical decision support. Model probabilities are estimates; "
    "risk bands are operational labels; validate data quality and customer context before outreach."
)
