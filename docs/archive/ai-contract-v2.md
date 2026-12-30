# Version 2 contract

The current contract, equations, policy defaults and source links are documented in:

- `README.md`: running the console, backend endpoints, unit conventions and training data schema.
- `src/tacticaltrack/static/methodology.md`: all calculations, assumptions, source links and validation limitations.
- `/docs` on the running service: exact request schemas.

Version 1's nine model features have been extended with height_cm and weight_kg. FEATURE_VERSION is 2; retrain models before use. Public tracking now uses `/analyze` in km/h and km, with one configured player and an explicitly started session. The old SI `/predict` is retained as a deprecated integration endpoint.

The source Word documents remain unchanged. Manager-defined zones and coaching suggestions extend the original document scope at the user's request.
