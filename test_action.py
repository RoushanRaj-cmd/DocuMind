import chainlit as cl
try:
    action = cl.Action(name="question", value="What is the property in the decoder?", label="What is the property in the decoder?")
    print("Success:", action)
except Exception as e:
    import traceback
    traceback.print_exc()
