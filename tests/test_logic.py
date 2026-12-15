
import sys
from pathlib import Path
import unittest
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from logic import validate_and_prepare, courier_metrics, city_metrics, message_is_safe

TODAY = "2026-12-15"

def row(order_id="A", courier="SwiftShip", city="Chennai", order="2026-12-01",
        promised="2026-12-05", delivered="2026-12-07", reason="Rain"):
    return {"order_id": order_id, "city": city, "courier": courier, "order_date": order,
            "promised_date": promised, "delivered_date": delivered, "delay_reason": reason}

class DelayLogicTests(unittest.TestCase):
    def test_delivered_late(self):
        x = validate_and_prepare(pd.DataFrame([row()]), TODAY)
        self.assertEqual(int(x.iloc[0].delay_days), 2)

    def test_delivered_early(self):
        x = validate_and_prepare(pd.DataFrame([row(delivered="2026-12-03")]), TODAY)
        self.assertEqual(int(x.iloc[0].delay_days), 0)
        self.assertFalse(bool(x.iloc[0].is_delayed))

    def test_delivered_on_time(self):
        x = validate_and_prepare(pd.DataFrame([row(delivered="2026-12-05")]), TODAY)
        self.assertEqual(int(x.iloc[0].delay_days), 0)

    def test_undelivered_and_overdue(self):
        x = validate_and_prepare(pd.DataFrame([row(delivered="")]), TODAY)
        self.assertEqual(int(x.iloc[0].delay_days), 10)
        self.assertEqual(x.iloc[0].delivery_status, "In transit")

    def test_undelivered_not_yet_due(self):
        x = validate_and_prepare(pd.DataFrame([row(promised="2026-12-20", delivered="")]), TODAY)
        self.assertEqual(int(x.iloc[0].delay_days), 0)

    def test_empty_csv_data_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            validate_and_prepare(pd.DataFrame(), TODAY)

    def test_missing_column_rejected(self):
        x = pd.DataFrame([{"order_id": "A"}])
        with self.assertRaisesRegex(ValueError, "Missing required"):
            validate_and_prepare(x, TODAY)

    def test_invalid_order_date_rejected(self):
        with self.assertRaisesRegex(ValueError, "valid dates"):
            validate_and_prepare(pd.DataFrame([row(order="not-a-date")]), TODAY)

    def test_promised_before_order_rejected(self):
        with self.assertRaisesRegex(ValueError, "earlier"):
            validate_and_prepare(pd.DataFrame([row(order="2026-12-10", promised="2026-12-05")]), TODAY)

    def test_courier_rate_uses_pandas_aggregates(self):
        x = validate_and_prepare(pd.DataFrame([row(), row(order_id="B", delivered="2026-12-05")]), TODAY)
        metrics = courier_metrics(x)
        self.assertEqual(int(metrics.iloc[0].total_orders), 2)
        self.assertAlmostEqual(float(metrics.iloc[0].delay_rate), 50.0)

    def test_city_metrics_grouping(self):
        x = validate_and_prepare(pd.DataFrame([row(), row(order_id="B", city="Pune")]), TODAY)
        self.assertEqual(set(city_metrics(x).city), {"Chennai", "Pune"})

    def test_customer_message_safety(self):
        self.assertTrue(message_is_safe("We are sorry for the inconvenience. Your order is being monitored.", "SwiftShip"))
        self.assertFalse(message_is_safe("We are sorry. SwiftShip is delayed.", "SwiftShip"))
        self.assertFalse(message_is_safe("We are sorry. Delivery is on 12/18/2026.", "SwiftShip"))
        self.assertFalse(message_is_safe(" ".join(["sorry"] * 61), "SwiftShip"))

if __name__ == "__main__":
    unittest.main(verbosity=2)
