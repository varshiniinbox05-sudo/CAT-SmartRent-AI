# Database Schema

## Table 1: Equipment

This table is based on the dataset provided in the hackathon problem statement.

| Column | Type | Description |
|--------|------|-------------|
| equipment_id | String (PK) | Unique Equipment ID |
| type | String | Equipment Type |
| site_id | String | Current Site ID |
| check_in_date | Date | Rental Check-in Date |
| check_out_date | Date | Rental Check-out Date |
| engine_hours_per_day | Float | Daily Engine Hours |
| idle_hours_per_day | Float | Daily Idle Hours |
| rental_days | Integer | Total Rental Days |
| last_operator_id | String | Last Operator ID |

---

## Table 2: Alerts

| Column | Type |
|--------|------|
| alert_id | Integer (PK) |
| equipment_id | String (FK) |
| alert_type | String |
| message | String |
| status | String |
| created_at | DateTime |

---

## Table 3: Predictions

| Column | Type |
|--------|------|
| prediction_id | Integer (PK) |
| equipment_id | String (FK) |
| prediction_type | String |
| prediction | String |
| confidence | Float |
| generated_at | DateTime |

---

## Relationships

Equipment
├── Alerts
└── Predictions