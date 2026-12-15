# Test Log

Test suite: `python -m unittest discover -s tests -v`

Result: **PASS** (exit code 0)

The suite contains 12 test methods covering late, early, on-time, overdue undelivered, not-yet-due undelivered, invalid/empty data, pandas grouping/rates, and message safety.

## Prompt improvement and re-test

Prompt improvement applied: the customer-message system prompt explicitly prohibits dates, timelines, courier names, operational details, blame, and delivery promises; it also instructs the model to apologize and reassure the customer. The app rejects unsafe output and retries once with a stricter correction instruction.

Re-test: automated local validation tests were run after this change. These tests verify the deterministic safety validator, not live Groq model behavior. Live Groq generation requires a user-supplied API key and was not represented as tested here.

## Output

```text
Spreadsheet runtime warmup failed during python startup
Traceback (most recent call last):
  File "/tmp/tmp.QlpUkOUI9D/artifact_tool_v2-2.8.66/artifact_tool/patches/warm_spreadsheet_runtime_on_startup.py", line 26, in warm_spreadsheet_runtime_on_startup
  File "/tmp/tmp.QlpUkOUI9D/artifact_tool_v2-2.8.66/artifact_tool/spreadsheet_warmup.py", line 785, in warm_spreadsheet_runtime
  File "/tmp/tmp.QlpUkOUI9D/artifact_tool_v2-2.8.66/artifact_tool/spreadsheet_warmup.py", line 718, in _warm_feature_flows
  File "/tmp/tmp.QlpUkOUI9D/artifact_tool_v2-2.8.66/artifact_tool/spreadsheet_warmup.py", line 509, in _warm_drawing_and_image_flows
  File "/tmp/tmp.QlpUkOUI9D/artifact_tool_v2-2.8.66/artifact_tool/generated/interface/models.py", line 32861, in bring_to_front
  File "/tmp/tmp.QlpUkOUI9D/artifact_tool_v2-2.8.66/artifact_tool/rpc/remote.py", line 764, in __call__
  File "/tmp/tmp.QlpUkOUI9D/artifact_tool_v2-2.8.66/artifact_tool/rpc/client.py", line 175, in call
artifact_tool.rpc.client.RemoteError: Element ordering requires an owning element collection.
test_city_metrics_grouping (test_logic.DelayLogicTests.test_city_metrics_grouping) ... ok
test_courier_rate_uses_pandas_aggregates (test_logic.DelayLogicTests.test_courier_rate_uses_pandas_aggregates) ... ok
test_customer_message_safety (test_logic.DelayLogicTests.test_customer_message_safety) ... ok
test_delivered_early (test_logic.DelayLogicTests.test_delivered_early) ... ok
test_delivered_late (test_logic.DelayLogicTests.test_delivered_late) ... ok
test_delivered_on_time (test_logic.DelayLogicTests.test_delivered_on_time) ... ok
test_empty_csv_data_rejected (test_logic.DelayLogicTests.test_empty_csv_data_rejected) ... ok
test_invalid_order_date_rejected (test_logic.DelayLogicTests.test_invalid_order_date_rejected) ... ok
test_missing_column_rejected (test_logic.DelayLogicTests.test_missing_column_rejected) ... ok
test_promised_before_order_rejected (test_logic.DelayLogicTests.test_promised_before_order_rejected) ... ok
test_undelivered_and_overdue (test_logic.DelayLogicTests.test_undelivered_and_overdue) ... ok
test_undelivered_not_yet_due (test_logic.DelayLogicTests.test_undelivered_not_yet_due) ... ok

----------------------------------------------------------------------
Ran 12 tests in 0.055s

OK
```
