# Tidepool Product FAQ

## What is Tidepool?

Tidepool is a monitoring platform for coastal sensor networks. It collects readings such as water temperature, salinity, wave height and turbidity from buoys and shore stations, and alerts operators when readings drift outside safe ranges.

## Plans and pricing

The Shoreline plan costs 49 euros per month and covers up to 25 sensors with 90 days of data retention. The Reef plan costs 299 euros per month for up to 500 sensors and 2 years of retention. The Abyss plan is custom-priced for unlimited sensors and unlimited retention.

Non-profit research groups receive a 40 percent discount on any plan.

## Data and alerts

Sensors report every 60 seconds by default; the interval can be set anywhere between 10 seconds and 1 hour. Alerts can be delivered by email, SMS, or webhook. A sensor that has not reported for 15 minutes is marked as silent and triggers a silent-sensor alert.

## Exporting data

Data can be exported as CSV or Parquet from the dashboard, or pulled through the REST API. API requests are limited to 600 per minute per organisation.

## Security

All data is encrypted at rest with AES-256 and in transit with TLS 1.3. Tidepool is hosted in EU data centres only. Customer data is deleted 30 days after an account is closed.

## Support

Shoreline customers get email support with a two working day response time. Reef and Abyss customers get a response within four hours, and Abyss customers also have a named support engineer.
