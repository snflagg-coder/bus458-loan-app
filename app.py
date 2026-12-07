import pickle
import pandas as pd
import streamlit as st

# Load the final model (decision tree saved from the final exam notebook)
with open('loan_approval_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Columns the model was trained on (after get_dummies)
feature_cols = list(model.feature_names_in_)

# Approval cutoff and lender payouts
cutoff = 0.5
payouts = {'A': 250, 'B': 350, 'C': 150}

st.title('Loan Approval Predictor')
st.write('Enter the applicant details to predict loan approval and find the lender with the highest expected payout.')

# Applicant inputs
fico = st.number_input('FICO score', min_value=300, max_value=850, value=650)
income = st.number_input('Monthly gross income ($)', min_value=0, max_value=50000, value=5000, step=100)
housing = st.number_input('Monthly housing payment ($)', min_value=0, max_value=20000, value=1500, step=50)
requested = st.number_input('Requested loan amount ($)', min_value=1000, max_value=500000, value=40000, step=1000)
reason = st.selectbox('Reason for loan', ['debt_conslidation', 'cover_an_unexpected_cost', 'credit_card_refinancing',
                                          'home_improvement', 'major_purchase', 'other'])
status = st.selectbox('Employment status', ['full_time', 'part_time', 'unemployed'])
sector = st.selectbox('Employment sector', ['information_technology', 'health_care', 'real_estate', 'financials',
                                            'consumer_staples', 'industrials', 'materials', 'communication_services',
                                            'energy', 'utilities', 'consumer_discretionary', 'Unknown'])
bankrupt = st.selectbox('Ever bankrupt or foreclosed?', ['No', 'Yes'])
lender = st.selectbox('Lender', ['A', 'B', 'C'])

if st.button('Predict'):
    # Score the applicant at each lender
    rows = []
    for name in ['A', 'B', 'C']:
        applicant = pd.DataFrame([{
            'Requested_Loan_Amount': requested,
            'FICO_score': fico,
            'Monthly_Gross_Income': income,
            'Monthly_Housing_Payment': housing,
            'Ever_Bankrupt_or_Foreclose': 1 if bankrupt == 'Yes' else 0,
            'Reason': reason,
            'Employment_Status': status,
            'Employment_Sector': sector,
            'Lender': name
        }])

        # Make dummy variables and line the columns up with the model
        X = pd.get_dummies(applicant, dtype=int).reindex(columns=feature_cols, fill_value=0)
        prob = model.predict_proba(X)[0, 1]
        rows.append({'Lender': name, 'Payout': payouts[name], 'Approval score': round(prob, 4),
                     'Predicted': 'Approved' if prob >= cutoff else 'Denied',
                     'Expected payout': round(prob * payouts[name], 2)})

    results = pd.DataFrame(rows)

    # Prediction for the chosen lender
    chosen = results[results['Lender'] == lender].iloc[0]
    if chosen['Predicted'] == 'Approved':
        st.success('Lender ' + lender + ': APPROVED (approval score ' + str(round(chosen['Approval score'] * 100, 1)) + '%)')
    else:
        st.error('Lender ' + lender + ': DENIED (approval score ' + str(round(chosen['Approval score'] * 100, 1)) + '%)')

    # Recommend the lender with the highest expected payout, only if that lender is predicted to approve
    st.subheader('Lender routing')
    approved = results[results['Predicted'] == 'Approved'].sort_values('Expected payout', ascending=False)
    if len(approved) == 0:
        st.warning('No lender is predicted to approve this applicant, so no routing is recommended.')
    else:
        best = approved.iloc[0]
        st.info('Recommended lender: ' + best['Lender'] + ' (expected payout $' + str(best['Expected payout']) + ')')

    st.dataframe(results.sort_values('Expected payout', ascending=False), hide_index=True)
    st.caption('Expected payout = approval score x lender payout (A = $250, B = $350, C = $150). Cutoff = 0.5.')
