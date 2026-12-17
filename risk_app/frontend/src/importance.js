// Rounded output from src/explain_models.py, using the 2013 validation sample.
// Display name, mean AUC decrease for the enhanced model, then the independent model.
export const importance = [
  ['Interest rate', 0.0600, null],
  ['Annual income', 0.0374, 0.0522],
  ['Loan amount', 0.0133, 0.0214],
  ['FICO lower bound', 0.0064, 0.0511],
  ['Recent credit inquiries', 0.0044, 0.0154],
  ['Loan purpose', 0.0043, 0.0146],
  ['Open accounts', 0.0025, 0.0053],
  ['Employment length', 0.0023, 0.0040],
  ['Revolving utilization', 0.0023, 0.0093],
  ['Debt-to-income ratio', 0.0019, 0.0034],
  ['Home ownership', 0.0008, 0.0028],
  ['Total accounts', 0.0004, 0.0026],
  ['Recent delinquencies', 0.0000, -0.0001],
  ['Public records', -0.0002, -0.0013],
  ['Revolving balance', -0.0004, 0.0037],
]
