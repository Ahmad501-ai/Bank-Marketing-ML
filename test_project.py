import json
import unittest
import threading
from urllib.request import urlopen, Request
from urllib.parse import urlencode
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from common import split_data, ROOT
from preprocessing import INPUTS, add_point_in_time_features
from prediction import predict_customer, schema, load_model, validate
from feature_importance import grouped_importance
from knn_from_scratch import KNNFromScratch
from local_preview import Handler

class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df,cls.tr,cls.va,cls.te,cls.yt,cls.yv,cls.ye=split_data()
        cls.defaults={**schema()['numeric_defaults'],**schema()['categorical_defaults']}
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True); cls.thread.start()
        cls.url=f'http://127.0.0.1:{cls.server.server_port}/'
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def test_saved_demo_examples(self):
        examples = json.loads((ROOT / 'demo_examples.json').read_text())
        self.assertEqual({e['result']['prediction'] for e in examples}, {'Yes', 'No'})
        for example in examples:
            expected = example['result']
            with self.subTest(expected=expected['prediction']):
                actual = predict_customer(example['inputs'])
                self.assertEqual(actual['prediction'], expected['prediction'])
                self.assertEqual(actual['threshold'], expected['threshold'])
                self.assertAlmostEqual(actual['score'], expected['score'])

    def test_fixed_split(self):
        self.assertEqual([len(self.tr),len(self.va),len(self.te)],[2883,618,618])
        self.assertEqual(len(set(self.tr.index)|set(self.va.index)|set(self.te.index)),4119)
    def test_no_leakage_and_pdays(self):
        x=self.tr.iloc[:10].copy(); y=add_point_in_time_features(x)
        self.assertNotIn('duration',y);self.assertNotIn('campaign',y)
        self.assertTrue(y.loc[x.pdays.eq(999),'pdays'].isna().all())
    def test_fresh_load_and_predict(self):
        result=predict_customer(self.defaults);self.assertTrue(0<=result['score']<=1)
        self.assertEqual(result['prediction'],'Yes' if result['score']>=.5 else 'No')
    def test_excluded_fields_do_not_change_score(self):
        x=self.tr.iloc[:4].copy(); other=x.copy(); other['duration']=99999; other['campaign']=99999
        np.testing.assert_allclose(load_model().predict_proba(x),load_model().predict_proba(other))
    def test_two_classes_and_input_matches(self):
        # Use development examples only, not final test data.
        allscores=load_model().predict_proba(self.tr)[:,1]
        for idx,expected in [(int(np.argmin(allscores)),'No'),(int(np.argmax(allscores)),'Yes')]:
            values=self.tr.iloc[idx][INPUTS].to_dict(); result=predict_customer(values)
            self.assertEqual(result['prediction'],expected);self.assertAlmostEqual(result['score'],allscores[idx])
    def test_invalid_input(self):
        with self.assertRaises(ValueError): predict_customer({**self.defaults,'age':-1})
        with self.assertRaises(ValueError): predict_customer({**self.defaults,'job':'not-a-category'})
        with self.assertRaises(ValueError): predict_customer({**self.defaults,'pdays':5,'previous':0})
    def test_missing_input_and_wrong_container(self):
        partial = self.defaults.copy()
        del partial["age"]
        with self.assertRaisesRegex(ValueError, "Missing field: age"):
            validate(partial)
        for values in (None, [], "invalid"):
            with self.subTest(type=type(values).__name__), self.assertRaises(ValueError):
                validate(values)

    def test_invalid_numeric_types_and_nonfinite_values(self):
        for value in (True, False, None, [], [38], np.array([38]),
                      "NaN", float("inf"), float("-inf"), 10**400, "bad"):
            with self.subTest(type=type(value).__name__), self.assertRaises(ValueError):
                validate({**self.defaults, "age": value})

    def test_all_numeric_boundaries(self):
        for field, (lo, hi) in schema()["numeric_ranges"].items():
            for boundary in (lo, hi):
                values = {**self.defaults, field: boundary}
                if field == "pdays":
                    values.update(previous=1, poutcome="failure")
                elif field == "previous" and boundary > 0:
                    values["poutcome"] = "failure"
                with self.subTest(field=field, boundary=boundary):
                    self.assertEqual(float(validate(values)[field].iloc[0]), boundary)
            for outside in (lo - 1, hi + 1):
                with self.subTest(field=field, outside=outside), self.assertRaises(ValueError):
                    validate({**self.defaults, field: outside})

    def test_fractional_integer_and_campaign_consistency(self):
        for update in ({"age": 38.5}, {"previous": 1.5}, {"pdays": 2.5},
                       {"pdays": 2}, {"poutcome": "success"}, {"previous": 1}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate({**self.defaults, **update})

    def test_invalid_category_types(self):
        for value in (None, 1, True, ["admin."], {"job": "admin."}, np.array(["admin."])):
            with self.subTest(type=type(value).__name__), self.assertRaises(ValueError):
                validate({**self.defaults, "job": value})

    def test_numeric_strings_match_direct_prediction(self):
        strings = {key: str(value) for key, value in self.defaults.items()}
        self.assertEqual(predict_customer(strings), predict_customer(self.defaults))

    def test_feature_importance_report(self):
        actual = grouped_importance(load_model())
        expected = pd.read_csv(ROOT / "reports" / "feature_importance.csv")
        self.assertEqual(set(actual.feature), set(INPUTS))
        self.assertAlmostEqual(actual.importance.sum(), 1.0)
        self.assertTrue(actual.importance.is_monotonic_decreasing)
        pd.testing.assert_frame_equal(actual, expected)

    def test_http_duplicate_input(self):
        data = (urlencode(self.defaults) + "&age=55").encode()
        with self.assertRaises(HTTPError) as ctx:
            urlopen(Request(self.url, data=data))
        self.assertEqual(ctx.exception.code, 400)
        with ctx.exception as response:
            self.assertIn(b"exactly one value per field", response.read())

    def test_missing_sentinel_with_prior_failure(self):
        values={**self.defaults,'pdays':999,'previous':1,'poutcome':'failure'}
        self.assertIn(predict_customer(values)['prediction'],['Yes','No'])
    def test_knn_small_exact(self):
        x=np.array([[0.],[2.],[5.],[8.]]);y=np.array([0,0,1,1]);q=np.array([[1.],[6.]])
        for p in [1,2]:
            for weights in ['uniform','distance']:
                ours=KNNFromScratch(3,p,weights).fit(x,y); lib=KNeighborsClassifier(n_neighbors=3,p=p,weights=weights).fit(x,y)
                np.testing.assert_allclose(ours.predict_proba(q),lib.predict_proba(q));np.testing.assert_array_equal(ours.predict(q),lib.predict(q))
    def test_knn_zero_distance_and_tie(self):
        x=np.array([[0.],[2.]]);y=np.array([0,1]);q=np.array([[0.],[1.]])
        for w in ['uniform','distance']:
            a=KNNFromScratch(2,2,w).fit(x,y); b=KNeighborsClassifier(n_neighbors=2,weights=w).fit(x,y)
            np.testing.assert_allclose(a.predict_proba(q),b.predict_proba(q));np.testing.assert_array_equal(a.predict(q),b.predict(q))
    def test_http_get(self):
        with urlopen(self.url) as r: self.assertEqual(r.status,200);self.assertIn(b'Predict subscription',r.read())
    def test_http_post_real_prediction(self):
        data=urlencode(self.defaults).encode(); expected=predict_customer(self.defaults)
        with urlopen(Request(self.url,data=data)) as r:
            self.assertEqual(r.status,200);body=r.read().decode();self.assertIn('Prediction: '+expected['prediction'],body);self.assertIn(f"{expected['score']:.3f}",body)
    def test_http_post_positive_prediction(self):
        scores=load_model().predict_proba(self.tr)[:,1]
        values=self.tr.iloc[int(np.argmax(scores))][INPUTS].to_dict()
        expected=predict_customer(values)
        with urlopen(Request(self.url,data=urlencode(values).encode())) as r:
            self.assertEqual(r.status,200);body=r.read().decode();self.assertIn('Prediction: Yes',body);self.assertIn(f"{expected['score']:.3f}",body)
    def test_http_invalid_input(self):
        with self.assertRaises(HTTPError) as ctx: urlopen(Request(self.url,data=urlencode({**self.defaults,'age':-1}).encode()))
        self.assertEqual(ctx.exception.code,400)

if __name__=='__main__': unittest.main(verbosity=2)
