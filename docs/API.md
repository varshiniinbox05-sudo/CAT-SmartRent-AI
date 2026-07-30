# API Documentation

## Equipment APIs

### Get All Equipment
GET /equipment

### Get Equipment by ID
GET /equipment/{equipment_id}

### Add Equipment
POST /equipment

### Update Equipment
PUT /equipment/{equipment_id}

### Delete Equipment
DELETE /equipment/{equipment_id}

---

## Rental APIs

### Check-In Equipment
POST /rental/checkin

### Check-Out Equipment
POST /rental/checkout

---

## Dashboard APIs

### Dashboard Summary
GET /dashboard

Returns:

{
  "total_equipment": 120,
  "available": 85,
  "rented": 28,
  "maintenance": 7
}

---

## Alerts

### Get Alerts
GET /alerts

### Generate Alert
POST /alerts

---

## AI APIs

### Demand Forecast
GET /forecast

### Anomaly Detection
GET /anomalies

### Smart Recommendations
GET /recommendations