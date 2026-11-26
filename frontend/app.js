(function () {
  'use strict';

  angular.module('solsticeDocsQA', [])
    .controller('DocsQAController', ['$http', '$timeout', function ($http, $timeout) {
      var vm = this;

      vm.tab = 'ask';
      vm.question = '';
      vm.useLlm = false;
      vm.loading = false;
      vm.result = null;
      vm.error = null;
      vm.health = null;
      vm.healthError = false;
      vm.examples = [];
      vm.docs = [];
      vm.gaps = null;
      vm.docFilter = '';
      vm.highlightDoc = null;

      function apiError(prefix) {
        return function (resp) {
          var detail = resp && resp.data && resp.data.detail;
          if (angular.isArray(detail)) { detail = detail.map(function (d) { return d.msg; }).join('; '); }
          vm.error = prefix + (detail ? ': ' + detail : (resp && resp.status === -1 ? ': backend unreachable' : ''));
        };
      }

      vm.loadHealth = function () {
        return $http.get('/api/health').then(function (r) {
          vm.health = r.data; vm.healthError = false;
        }, function () { vm.healthError = true; });
      };

      vm.loadExamples = function () {
        return $http.get('/api/examples').then(function (r) { vm.examples = r.data; },
          apiError('Could not load example questions'));
      };

      vm.loadDocs = function () {
        return $http.get('/api/docs').then(function (r) { vm.docs = r.data; },
          apiError('Could not load documents'));
      };

      vm.loadGaps = function () {
        return $http.get('/api/analytics/gaps').then(function (r) { vm.gaps = r.data; },
          apiError('Could not load analytics'));
      };

      vm.ask = function (text) {
        if (text) { vm.question = text; }
        var q = (vm.question || '').trim();
        if (!q || vm.loading) { return; }
        vm.loading = true; vm.error = null; vm.result = null;
        $http.post('/api/ask', { question: q, use_llm: !!vm.useLlm })
          .then(function (r) { vm.result = r.data; }, apiError('Could not get an answer'))
          .finally(function () { vm.loading = false; });
      };

      vm.setTab = function (tab) {
        vm.tab = tab; vm.error = null;
        if (tab === 'gaps') { vm.loadGaps(); }
        if (tab === 'docs' && !vm.docs.length) { vm.loadDocs(); }
      };

      vm.openDoc = function (docId) {
        vm.setTab('docs');
        vm.docFilter = '';
        vm.highlightDoc = docId;
        $timeout(function () {
          var el = document.getElementById('doc-' + docId);
          if (el) { el.scrollIntoView({ behavior: 'smooth', block: 'start' }); }
        }, 50);
      };

      // Bar fills to 100% at 2x the answer threshold, so "just passed" reads as ~half full.
      vm.strengthPct = function (res) {
        if (!res || !vm.health) { return 0; }
        var pct = (res.confidence / (2 * vm.health.min_bm25_score)) * 100;
        return Math.max(4, Math.min(100, Math.round(pct)));
      };

      vm.mailSubject = function () {
        return encodeURIComponent('Docs question: ' + (vm.result ? vm.result.question : ''));
      };

      vm.loadHealth();
      vm.loadExamples();
      vm.loadDocs();
    }]);
})();
