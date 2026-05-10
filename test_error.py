import chainlit as cl
q = "What is the property in the decoder?"
try:
    cl.Action(name="question", payload={"value": q}, label=q)
except Exception as e:
    import traceback
    traceback.print_exc()

