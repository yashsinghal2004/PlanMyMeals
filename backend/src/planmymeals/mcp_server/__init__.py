"""Model Context Protocol (MCP) interface to PlanMyMeals.

A second front door next to the REST API and the LangGraph chat: external agent clients (Claude Desktop,
Cursor, other agents) get typed tools, while every guardrail (crisis screen, calorie floors, allergy filter,
plan verifier, per-user isolation) still runs server-side in the existing services.
"""
