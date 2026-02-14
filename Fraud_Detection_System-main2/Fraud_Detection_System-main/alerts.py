
import streamlit as st
from twilio.rest import Client

def send_twilio_alert(message):
    try:
        account_sid = st.secrets["twilio"]["account_sid"]
        auth_token  = st.secrets["twilio"]["auth_token"]
        from_sms    = st.secrets["twilio"]["from_sms"]
        to_sms      = st.secrets["twilio"]["to_sms"]

        client = Client(account_sid, auth_token)
        client.messages.create(
            body=message,
            from_=from_sms,
            to=to_sms
        )
        st.success("✅ SMS alert sent successfully!")
    except Exception as e:
        st.error(f"❌ Twilio alert failed: {e}")


