# Engineering Practices

## Code review

Every change to the main branch needs approval from at least one other engineer. Changes to the billing service or to authentication need two approvals, one of them from the owning team. Reviewers should respond within one working day.

## Deployments

We deploy Tidepool to production on weekdays between 09:00 and 16:00 Lisbon time. There are no deployments on Fridays after 12:00 and none during the end-of-year freeze from 20 December to 3 January.

Each deploy goes to the canary region (eu-south) first and is held there for 30 minutes. If the error rate rises by more than 2 percent during the canary window, the deploy is rolled back automatically.

## On-call

Engineers join the on-call rotation after their first three months. A rotation shift lasts one week, Monday 10:00 to Monday 10:00. On-call engineers are paid a flat 300 euros per week, plus 60 euros for every page received outside working hours.

### Incident severity

- SEV1: Tidepool is down or sensor data is being lost for more than 10 percent of customers. Page immediately; the incident commander posts an update every 30 minutes.
- SEV2: a major feature is broken for many customers but data is safe. Respond within one hour.
- SEV3: minor bug or degraded performance. Handle in normal working hours.

Every SEV1 and SEV2 gets a blameless postmortem, published within five working days.

## Tech stack

The Tidepool backend is written in Rust and Python. Sensor readings are stored in TimescaleDB. The web dashboard uses SvelteKit. Background jobs run on a queue called Undertow, which we built in-house.
